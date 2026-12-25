"""summary.csv, report.md and the archive to send back."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

from . import metrics
from .config import ROOT, UserError

HOW_TO_READ = """\
- **Times** are medians over the window. One request at a time, greedy decoding, exact output length.
- **Energy** covers the whole window, small pauses between requests included. *Net* is after subtracting idle
  power (measured with no engine loaded). Decode energy per token is the PxN request minus the Px1 request,
  over N - 1.
- **This is a test of the benchmark, not a result.** Short windows, a shared node, and a GPU without BF16.
- **Every precision runs the Triton attention kernel.** FlashAttention needs a newer GPU. On the A100 the
  16-bit models use it, so that kernel is not tested here.
- **Eager mode.** `control`, `overflow` and offloaded `smoke` cells run without CUDA graphs. Compare them with
  each other, not with `memory`.
- **INT8 here is per-channel W8A8** (LM head and embedding in FP16). TinyLlama.c uses Q8_0, with one scale per
  32 weights. Both are 8-bit, but they are not the same format.
- **Nominal** values are derived from tensor sizes and the measured speed. They are not measured.
- An empty value has its reason in the `null_reasons` column of `summary.csv`."""


def _n(value, digits: int = 1, scale: float = 1.0) -> str:
    if value is None:
        return "-"
    text = f"{value * scale:,.{digits}f}"
    return text.removeprefix("-") if float(text.replace(",", "")) == 0 else text


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [f"| {' | '.join(header)} |", f"| {' | '.join(['---', *['---:'] * (len(header) - 1)])} |"]
    return "\n".join(lines + [f"| {' | '.join(map(str, row))} |" for row in rows]) + "\n"


def _pivot(rows: list[dict], cell_text, keep) -> str:
    """Shapes down, model and precision across."""
    rows = [r for r in rows if keep(r)]
    columns = list(dict.fromkeys((r["model"], r["precision"]) for r in rows))
    shapes = list(dict.fromkeys((r["input_tokens"], r["output_tokens"]) for r in rows))
    found = {(r["model"], r["precision"], r["input_tokens"], r["output_tokens"]): r for r in rows}
    body = []
    for p, n in shapes:
        cells = [found.get((*c, p, n)) for c in columns]
        body.append([f"{p}x{n}", *["-" if r is None else cell_text(r) for r in cells]])
    names = [f"{m.removeprefix('llama-').split('-')[1].upper()} {q.upper()}" for m, q in columns]
    return _table(["tokens", *names], body)


def _machine(env: dict) -> list[str]:
    gpu, cpu, numa = env["gpu"], env["cpu"], env["numa"]
    node = f"bound to node {numa['node']}" if numa["node"] is not None else f"not bound ({numa['reason']})"
    commit = (env["git_commit"] or "unknown")[:12] + (" with local changes" if env["git_modified"] else "")
    return [
        f"- GPU: {gpu['name']}, driver {gpu['driver']}, limit {_n(gpu['power_limit_w'], 0)} W, "
        f"PCIe up to gen {gpu['pcie_gen_max_system']} x{gpu['pcie_width_max']}",
        f"- CPU: {cpu.get('Socket(s)')} x {cpu.get('Model name')}, governor {cpu.get('governor')}",
        f"- Memory: {cpu.get('NUMA node(s)')} NUMA nodes, engine {node}",
        f"- System: {env['os']}, kernel {env['kernel']}",
        f"- Software: vLLM {env['versions']['vllm']}, PyTorch {env['versions']['torch']}, benchmark {commit}",
    ]


def _offload_section(rows: list[dict]) -> str:
    body = []
    for r in rows:
        body.append([
            r["cell"].replace("llama-3.1-", "").replace("llama-3.2-", "").replace("__", " "),
            r["offload_backend"] or "-", _n(r["weights_in_host_bytes"], 1, 1e-9), _n(r["ttft_s"], 1, 1e3),
            _n(r["decode_tps"], 2), _n(r["pcie_gbps_measured"], 1),
            _n(r["pcie_bytes_per_step_nominal"], 2, 1e-9),
            _n(r["pcie_bytes_per_output_token_measured"], 2, 1e-9),
            _n(r["gpu_j_per_output_token"], 2), _n(r["server_j_per_output_token"], 2),
        ])  # fmt: skip
    header = ["cell", "backend", "GB in host RAM", "TTFT ms", "decode tok/s", "PCIe GB/s measured",
              "GB/token nominal", "GB/token measured", "GPU J/token", "server J/token"]  # fmt: skip
    return _table(header, body)


def markdown(run_dir: Path, rows: list[dict], idle: dict) -> str:
    env = json.loads((run_dir / "environment.json").read_text())
    ok = [r for r in rows if r["status"] == "ok"]
    out = [f"# Quadro RTX 6000 test run: {run_dir.name}\n"]
    if env["fake"]:
        out.append("> **FAKE RUN.** Made without a GPU to test the pipeline. These numbers mean nothing.\n")
    out.append(f"{len(ok)} of {len(rows)} cells measured.\n")
    out.append("A cell is one model, one precision and one shape. The shape "
               "128x32 means 128 prompt tokens and 32 output tokens.\n")  # fmt: skip
    out += ["## Machine\n", *_machine(env), ""]

    main = [r for r in ok if r["suite"] == "memory"] or [r for r in ok if r["suite"] == "smoke"]
    pivoted = [r for r in main if not r["offload_gib"]]
    if pivoted:

        def decode(r: dict) -> bool:
            return r["output_tokens"] > 1

        def pair(what: str):
            return lambda r: f"{_n(r[f'gpu_{what}'], 3)} / {_n(r[f'server_{what}'], 3)}"

        out += [
            "## Time to first token (ms)\n",
            _pivot(pivoted, lambda r: _n(r["ttft_s"], 1, 1e3), lambda r: True),
        ]
        out += ["## Decode speed (tokens/s)\n", _pivot(pivoted, lambda r: _n(r["decode_tps"]), decode)]
        out += ["## Energy per output token (J, GPU / whole server)\n",
                _pivot(pivoted, pair("j_per_output_token"), decode)]  # fmt: skip
        out += ["Net of idle power:\n", _pivot(pivoted, pair("j_per_output_token_net"), decode)]
        out += ["## Energy per prompt token (J, GPU / whole server)\n",
                _pivot(pivoted, pair("j_per_prompt_token"), lambda r: not decode(r))]  # fmt: skip
        out += ["## Memory bandwidth in decode (GB/s nominal, share of the 624 GB/s peak)\n",
                _pivot(pivoted, lambda r: f"{_n(r['hbm_read_gbps_nominal'], 0)} "
                       f"({_n(r['hbm_fraction_of_peak_nominal'], 0, 100)}%)", decode)]  # fmt: skip

    offload = [r for r in ok if r["suite"] in ("control", "overflow") or r["offload_gib"]]
    if offload:
        out += ["## PCIe: weights in host RAM\n", _offload_section(offload)]
        out.append(
            "*Nominal* assumes each offloaded weight crosses PCIe once per output token. Reading a "
            "long prompt can move the same weights several times.\n"
        )

    out.append("## Power\n")
    body = [
        [name, _n(idle[key]["gpu"], 0), _n(idle[key]["server"], 0)]
        for key, name in (("empty", "idle, no engine"), ("engine", "idle, 8B FP16 loaded"))
        if idle[key]["gpu"] is not None or idle[key]["server"] is not None
    ]
    for suite in dict.fromkeys(r["suite"] for r in ok):
        for column, label in (("gpu_avg_power_w", "GPU"), ("server_avg_power_w", "server")):
            values = [r[column] for r in ok if r["suite"] == suite and r[column] is not None]
            if label == "GPU":
                line = [
                    f"{suite}, range over cells",
                    f"{min(values):.0f} to {max(values):.0f}" if values else "-",
                ]
            else:
                line.append(f"{min(values):.0f} to {max(values):.0f}" if values else "-")
        body.append(line)
    out.append(_table(["", "GPU W", "server W"], body))
    refresh = idle["refresh_s"]
    if all(r["server_avg_power_w"] is None for r in ok):
        out.append(f"No server energy: {env.get('no_server_power', 'no usable power samples')}.\n")
    elif refresh is None:
        out.append("**The server's power reading never changed.** Treat server energy as unknown.\n")
    elif refresh is not None:
        slow = " **This is slow; treat server energy with care.**" if refresh > 2 else ""
        out.append(f"The server's power reading refreshes about every {refresh:.2f} s.{slow}\n")

    kernels = dict.fromkeys((r["precision"], r["attention_backend"], bool(r["eager"])) for r in ok)
    if kernels:
        listed = [f"{q.upper()} {b}{' (eager)' if e else ''}" for q, b, e in kernels]
        out.append(f"Attention kernels used: {', '.join(listed)}.\n")

    out.append("## Warnings\n")
    skipped = json.loads((run_dir / "plan.json").read_text())["skipped"]
    every = [n for n in ok[0]["warnings"].split("; ") if n] if len(ok) > 1 else []
    every = [n for n in every if all(n in r["warnings"].split("; ") for r in ok)]
    notes = [f"- **all cells**: {n}" for n in every]
    missing: dict[tuple, list[str]] = {}
    for r in rows:
        own = "; ".join(n for n in r["warnings"].split("; ") if n not in every)
        if r["status"] != "ok":
            load, shape = r["cell"].rsplit("__", 1)
            missing.setdefault((load, own), []).append(shape)
        elif own:
            notes.append(f"- `{r['cell']}` {own}")
    notes += [f"- `{load}` **not measured** ({' '.join(s)}): {why}" for (load, why), s in missing.items()]
    notes += [f"- `{s['cell']}` skipped: {s['reason']}" for s in skipped]
    notes += [f"- {event}" for event in env["events"]]
    out += [*(notes or ["None."]), "", "## How to read this\n", HOW_TO_READ, ""]
    return "\n".join(out)


def rebuild(run_dir: Path) -> None:
    rows, idle = metrics.compute(run_dir)
    metrics.write_csv(run_dir / "summary.csv", rows, fake=_is_fake(run_dir))
    (run_dir / "report.md").write_text(markdown(run_dir, rows, idle))


def _is_fake(run_dir: Path) -> bool:
    return json.loads((run_dir / "plan.json").read_text())["fake"]


def _without_paths(data: bytes) -> bytes:
    """Engine logs can hold absolute paths, which would carry the user's name."""
    for path, name in ((ROOT, b"<repo>"), (Path.home().resolve(), b"~"), (Path.home(), b"~")):
        if len(str(path)) > 1:
            data = data.replace(str(path).encode(), name)
    return data


def pack(run_dir: Path, allow_fake: bool) -> Path:
    fake = _is_fake(run_dir)
    if fake and not allow_fake:
        raise UserError("This is a fake run; its numbers mean nothing and it is not packed.")
    rebuild(run_dir)
    target = ROOT / f"{'FAKE_' if fake else ''}{run_dir.name}.tar.gz"
    with tarfile.open(target, "w:gz") as archive:
        for path in sorted(p for p in run_dir.rglob("*") if p.is_file() and "fake-bin" not in p.parts):
            data = path.read_bytes()
            if path.suffix != ".gz":
                data = _without_paths(data)
            info = tarfile.TarInfo(f"{run_dir.name}/{path.relative_to(run_dir)}")
            info.size, info.mtime, info.mode = len(data), int(path.stat().st_mtime), 0o644
            archive.addfile(info, io.BytesIO(data))
    return target
