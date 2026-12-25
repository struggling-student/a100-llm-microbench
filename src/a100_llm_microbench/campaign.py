"""Runs a plan: one process per engine load, results saved after each cell, failures recorded."""

from __future__ import annotations

import contextlib
import datetime as dt
import importlib.metadata
import json
import os
import platform
import re
import select
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from . import capacity, config, doctor, energy, metrics, report, telemetry
from .config import ROOT, Load, Plan, Shape, UserError, write_json
from .engine import ENVIRONMENT

SILENCE_LIMIT_S = 3 * 3600  # no event for this long means the engine hangs; one 70B cell can take an hour
MEMORY_SLACK_BYTES = 500 * 2**20


def results_root(fake: bool) -> Path:
    return ROOT / ("results-fake" if fake else "results")


def all_runs(fake: bool) -> list[Path]:
    """Oldest first: the names start with the time."""
    return sorted(p.parent.resolve() for p in results_root(fake).glob("*/plan.json"))


def _cell_status(run_dir: Path, cell: str) -> str:
    path = run_dir / "cells" / cell / "cell.json"
    return json.loads(path.read_text())["status"] if path.exists() else "missing"


def _run_to_resume(fake: bool) -> Path:
    """The newest run with cells that never ran, else the newest with failed cells."""
    for wanted in ("missing", "failed"):
        for run in reversed(all_runs(fake)):
            plan = Plan.from_dict(json.loads((run / "plan.json").read_text()))
            cells = [load.cell_id(shape) for load, shape in plan.cells]
            if not run.name.endswith("_smoke") and wanted in {_cell_status(run, c) for c in cells}:
                return run
    raise UserError("There is no unfinished run. Start a new one with: ./bench run")


def find_run(name: str | None, fake: bool) -> Path:
    """A run by name or path, or the newest one."""
    root = results_root(fake)
    if name:
        for candidate in (Path(name), root / name):
            if (candidate / "plan.json").exists():
                return candidate.resolve()
        raise UserError(f"No run called '{name}'. List them with: ls {root.name}")
    runs = all_runs(fake)
    if runs:
        return runs[-1]
    raise UserError(f"No results in {root.name}/ yet. Start with: ./bench smoke")


def _text(command: list[str]) -> str | None:
    try:
        done = subprocess.run(command, capture_output=True, text=True, timeout=20, cwd=ROOT)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def _version(package: str) -> str | None:
    try:
        return importlib.metadata.version(package)
    except importlib.metadata.PackageNotFoundError:
        return None


def _cpu() -> dict:
    fields = {}
    for line in (_text(["lscpu"]) or "").splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    names = ["Model name", "Socket(s)", "Core(s) per socket", "Thread(s) per core", "NUMA node(s)"]
    governor = Path("/sys/devices/system/cpu/cpu0/cpufreq/scaling_governor")
    return {name: fields.get(name) for name in names} | {
        "governor": governor.read_text().strip() if governor.exists() else None
    }


def environment(gpu, plan: Plan, node: int | None, node_reason: str, fake: bool) -> dict:
    checkpoints = {}
    for key in dict.fromkeys(load.checkpoint for load in plan.loads):
        spec = config.models()["checkpoints"][key]
        checkpoints[key] = {k: spec[k] for k in ("repo", "revision", "files")}
    commit = _text(["git", "rev-parse", "HEAD"])
    return {
        "fake": fake,
        "created_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "host": socket.gethostname(),
        "os": doctor._os_release(),
        "kernel": platform.release(),
        "cpu": _cpu(),
        "gpu": gpu.info(),
        "numa": {
            "node": node,
            "reason": node_reason,
            "memory": node is not None and telemetry.node_memory(node),
        },
        "versions": {p: _version(p) for p in ("vllm", "torch", "transformers", "nvidia-ml-py")}
        | {"python": platform.python_version()},
        "git_commit": commit,
        "git_modified": bool(_text(["git", "status", "--porcelain", "--untracked-files=no"])),
        "checkpoints": checkpoints,
        "idle": {},
        "events": [],
    }


class EngineFailure(Exception):
    pass


def root_cause(log: Path, offset: int, message: str) -> str:
    """vLLM often raises "see the root cause above". Find that cause in what this process wrote to the log."""
    if "root cause" not in message:
        return message
    with open(log, "rb") as handle:
        handle.seek(offset)
        text = handle.read().decode(errors="replace")
    found = [
        (" ERROR " in line, f"{match[1]}: {match[2].strip()[:400]}")
        for line in text.splitlines()
        if (match := re.search(r"\b(\w*(?:Error|Exception)): (.+)", line))
        and "root cause" not in line
        and match[1] != "EngineDeadError"
    ]
    logged = [cause for is_error, cause in found if is_error]
    return logged[0] if logged else found[-1][1] if found else message


class Campaign:
    def __init__(self, run_dir: Path, plan: Plan, gpu, fake: bool, env: dict) -> None:
        self.run_dir, self.plan, self.gpu, self.fake, self.env = run_dir, plan, gpu, fake, env
        self.node = env["numa"]["node"]
        self.worker: subprocess.Popen | None = None
        self.sampler: telemetry.GpuSampler | None = None
        self.power: telemetry.NodePower | None = None
        self.began = time.monotonic()
        self.estimated_done = 0.0
        self.estimated_before = 0.0  # the part of it that an earlier start of this run did
        self.position = 0

    # Bookkeeping

    def cell_status(self, cell: str) -> str:
        return _cell_status(self.run_dir, cell)

    def pending(self, load: Load) -> list[str]:
        return [s for s in load.shapes if self.cell_status(load.cell_id(s)) != "ok"]

    def note(self, text: str) -> None:
        self.env["events"].append(f"{dt.datetime.now(dt.UTC):%H:%M:%S} {text}")
        self.save_environment()

    def save_environment(self) -> None:
        write_json(self.run_dir / "environment.json", self.env)

    def fail(self, load: Load, shape: str, error: str) -> None:
        cell = load.cell_id(shape)
        folder = self.run_dir / "cells" / cell
        folder.mkdir(parents=True, exist_ok=True)
        write_json(
            folder / "cell.json", {"cell": cell, "status": "failed", "fake": self.fake, "error": error}
        )
        self.progress(load, shape, f"FAILED: {error}")

    def progress(self, load: Load, shape: str, text: str) -> None:
        self.position += 1
        self.estimated_done += capacity.estimate_cell_s(load, Shape.parse(shape))
        elapsed = time.monotonic() - self.began
        left = self.estimated_total - self.estimated_done
        if not self.fake:
            left = _corrected(left, self.estimated_done - self.estimated_before, elapsed)
        offload = f" offload {load.offload_gib:g}" if load.offload_gib else ""
        name = f"{load.suite} {load.model.removeprefix('llama-')} {load.precision}{offload} {shape}"
        clock = f"{_clock(elapsed)} elapsed, about {_clock(max(left, 0))} left"
        print(f"[{self.position:>2}/{self.total}] {name:<42} {text:<46} {clock}", flush=True)

    # Hardware around the engine

    def start_sampling(self, server_power: bool) -> None:
        self.sampler = telemetry.GpuSampler(self.gpu, self.run_dir / "gpu.csv")
        self.sampler.start()
        if not server_power:
            self.env["no_server_power"] = "server power was switched off with --no-server-power"
            self.save_environment()
            return
        path = self.run_dir / "node.csv"
        if self.fake:
            from .fake_engine import node_power_command

            command, variables = node_power_command(self.run_dir)
            self.power = telemetry.NodePower(path, command, variables)
        else:
            self.power = telemetry.NodePower(path)
        size = path.stat().st_size if path.exists() else 0
        self.power.start()
        deadline = time.monotonic() + 15
        while time.monotonic() < deadline:
            if path.stat().st_size > size + 20:
                return
            time.sleep(0.1)
        raise UserError(
            "The server's power cannot be read. Try: sudo ipmitool dcmi power reading\n"
            "To measure everything except server energy, add --no-server-power."
        )

    def check_power(self) -> None:
        if self.power is not None and not self.power.alive():
            self.note("the server power sampler had stopped and was started again")
            self.power.start()

    def stop_sampling(self) -> None:
        if self.power is not None and self.power.alive():
            time.sleep(1.5)  # the last window needs a reading after its end
        for sampler in (self.power, self.sampler):
            if sampler is not None:
                sampler.stop()
        if self.sampler and self.sampler.error:
            self.note(f"some GPU samples were lost: {self.sampler.error}")

    def idle_baseline(self) -> None:
        protocol = self.plan.loads[0].protocol
        settle, seconds = protocol["settle_seconds"], protocol["idle_seconds"]
        print(f"Measuring idle power for {seconds:g} s, after {settle:g} s of rest", flush=True)
        for last in (False, True):
            time.sleep(settle)
            idle = {"start_epoch": time.time(), "gpu_energy_mj": [self.gpu.energy_mj(), None]}
            time.sleep(seconds)
            idle["gpu_energy_mj"][1] = self.gpu.energy_mj()
            idle["end_epoch"] = time.time()
            time.sleep(1.5)  # a reading after the end is needed to judge it
            node = telemetry.Series(self.run_dir / "node.csv").column("power_w")
            if last or not metrics.idle_power(idle, *node, None)["warning"]:
                break
            print("It was not steady; measuring it once more", flush=True)
        self.env["idle"]["empty"] = idle
        self.save_environment()

    def wait_for_free_gpu(self) -> None:
        limit = self.baseline_bytes + MEMORY_SLACK_BYTES
        deadline = time.monotonic() + 60
        while self.gpu.memory_used_bytes() > limit:
            if time.monotonic() > deadline:
                used = self.gpu.memory_used_bytes() / 1e9
                raise EngineFailure(f"GPU memory was not free before loading ({used:.1f} GB in use)")
            time.sleep(0.5)

    # The engine process

    def stop_worker(self, patience_s: float) -> int | None:
        """Wait for the engine process, then make sure. Returns its exit status."""
        worker, self.worker = self.worker, None
        if worker is None:
            return None
        with contextlib.suppress(subprocess.TimeoutExpired):
            worker.wait(timeout=patience_s)
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(worker.pid, signal.SIGKILL)  # what is left of its group, vLLM's own children included
        code = worker.wait()
        worker.stdin.close()
        return code

    def attempt(
        self, load: Load, shapes: list[str], prefetch: bool, folder: Path
    ) -> tuple[list[str], str, str]:
        """One engine process. Returns the finished shapes, the shape that failed, and the error."""
        self.wait_for_free_gpu()
        self.check_power()
        node = self.node
        if node is not None and not self.fake and not doctor.fits_on_node(node, load.offload_gib):
            node = None
            self.note(f"{load.id}: not bound, NUMA node {self.node} has too little free memory")
        job = {
            "load": load.to_dict(), "shapes": shapes, "prefetch": prefetch, "fake": self.fake,
            "numa_node": node, "instance": uuid.uuid4().hex[:8], "run_dir": str(self.run_dir),
            "model_path": str(config.checkpoint_dir(load.checkpoint).relative_to(ROOT)),
            "idle_with_engine": "engine" not in self.env["idle"],
        }  # fmt: skip
        job_file = folder / f"{job['instance']}.json"
        write_json(job_file, job)
        read_end, write_end = os.pipe()
        command = [sys.executable, "-m", "a100_llm_microbench.worker", str(job_file), str(write_end)]
        if node is not None:
            command = ["numactl", f"--cpunodebind={node}", f"--membind={node}", *command]
        variables = {k: v for k, v in os.environ.items() if not k.startswith("VLLM_")} | ENVIRONMENT
        variables |= {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "CUDA_VISIBLE_DEVICES": str(self.gpu.index)}
        suffix = "__prefetch" if prefetch else ""
        log_path = self.run_dir / "logs" / f"{load.id}{suffix}.log"
        offset = log_path.stat().st_size if log_path.exists() else 0
        with open(log_path, "ab") as log:
            self.worker = subprocess.Popen(
                command, cwd=ROOT, env=variables, stdin=subprocess.PIPE, stdout=log, stderr=log,
                pass_fds=[write_end], start_new_session=True,
            )  # fmt: skip
        os.close(write_end)

        done: list[str] = []
        current, error = "", ""
        by_cell = {load.cell_id(s): s for s in shapes}
        try:
            for event in _events(read_end):
                kind = event["event"]
                if kind == "loaded":
                    print(
                        f"        engine ready in {event['seconds']:.0f} s ({event['attention']})", flush=True
                    )
                elif kind == "idle":
                    self.env["idle"]["engine"] = event["idle"]
                    self.save_environment()
                elif kind == "start":
                    current = by_cell[event["cell"]]
                elif kind == "done":
                    done.append(current)
                    self.progress(load, current, _numbers(event))
                    current = ""
                elif kind == "error":
                    error = event["message"]
        except EngineFailure as exc:
            error = str(exc)
            self.stop_worker(0)
        finally:
            os.close(read_end)
        if self.worker is not None:
            code = self.stop_worker(120 if not error else 30)
            if len(done) < len(shapes) and not error:
                error = f"the engine process ended without a message (exit status {code})"
        return done, current, root_cause(log_path, offset, error)

    def run_load(self, load: Load, folder: Path) -> None:
        shapes = self.pending(load)
        skipped = len(load.shapes) - len(shapes)
        self.position += skipped
        before = sum(capacity.estimate_cell_s(load, Shape.parse(s)) for s in load.shapes if s not in shapes)
        self.estimated_done += before
        self.estimated_before += before
        if not shapes:
            self.estimated_before += capacity.estimate_load_s(load)
            return
        prefetch, first = False, True
        while shapes:
            how = " with the prefetch backend" if prefetch else ""
            minutes = max(1, round(capacity.estimate_load_s(load) / 60))
            print(f"        loading {load.id}{how} (about {minutes} min, estimate)", flush=True)
            try:
                done, failed, error = self.attempt(load, shapes, prefetch, folder)
            except EngineFailure as exc:
                done, failed, error = [], "", str(exc)
            shapes = [s for s in shapes if s not in done]
            if not shapes:
                break
            self.note(f"{load.id}: {error}")
            if not done and first and load.prefetch_fallback and not prefetch:
                print(f"        no cell finished ({error}); trying once more with prefetch", flush=True)
                prefetch = True
                continue
            first = False
            if not done and not failed:  # the load itself failed; trying again would fail again
                for shape in shapes:
                    self.fail(load, shape, f"engine did not load: {error}")
                break
            if failed:
                self.fail(load, failed, error)
                shapes.remove(failed)

    # The whole run

    def run(self, server_power: bool) -> None:
        todo = [load for load in self.plan.loads if self.pending(load)]
        self.total = len(self.plan.cells)
        self.estimated_total = _estimate(self.plan)
        self.baseline_bytes = self.gpu.memory_used_bytes()
        (self.run_dir / "logs").mkdir(exist_ok=True)
        interrupted = False
        try:
            with tempfile.TemporaryDirectory() as folder:
                self.start_sampling(server_power)
                if "empty" not in self.env["idle"]:
                    self.idle_baseline()
                for load in self.plan.loads:
                    self.estimated_done += capacity.estimate_load_s(load)
                    self.run_load(load, Path(folder))
                    if load in todo:
                        self.refresh_report()
        except KeyboardInterrupt:
            interrupted = True
            print("\nStopping the engine and the samplers", flush=True)
        finally:
            signal.signal(signal.SIGINT, signal.SIG_IGN)  # a second Ctrl-C must not skip the cleanup
            self.stop_worker(0)
            self.stop_sampling()
            signal.signal(signal.SIGINT, signal.default_int_handler)
        self.env["events_end_utc"] = dt.datetime.now(dt.UTC).isoformat(timespec="seconds")
        times, watts = telemetry.Series(self.run_dir / "node.csv").column("power_w")
        self.env["bmc_refresh_s"] = energy.refresh_interval_s(times, watts)
        self.save_environment()
        report.rebuild(self.run_dir)
        if interrupted:
            flag = " --fake" if self.fake else ""
            if self.plan.suites == ["smoke"]:
                flag += "" if server_power else " --no-server-power"
                print(f"Stopped. Start again with: ./bench smoke{flag}")
            else:
                name = self.run_dir.name
                print(f"Stopped. Finished cells are saved. Continue with: ./bench run --resume {name}{flag}")
            raise SystemExit(130)

    def refresh_report(self) -> None:
        try:
            report.rebuild(self.run_dir)
        except Exception as exc:  # a reporting problem must not cost the measurements still to come
            self.note(f"interim report failed: {type(exc).__name__}: {exc}")


def _events(fd: int):
    """JSON lines from the engine process until it closes the pipe."""
    buffer = b""
    while True:
        if not select.select([fd], [], [], SILENCE_LIMIT_S)[0]:
            raise EngineFailure(f"the engine was silent for {SILENCE_LIMIT_S // 60} minutes and was stopped")
        chunk = os.read(fd, 65536)
        if not chunk:
            return
        *lines, buffer = (buffer + chunk).split(b"\n")
        for line in lines:
            yield json.loads(line)


def _numbers(event: dict) -> str:
    parts = []
    if event["ttft_s"] is not None:
        parts.append(f"first token {event['ttft_s'] * 1000:.1f} ms")
    if event["decode_tps"] is not None:
        parts.append(f"decode {event['decode_tps']:.1f} tok/s")
    return ", ".join(parts)


def _clock(seconds: float) -> str:
    minutes = round(seconds / 60)
    return f"{minutes // 60}h{minutes % 60:02d}"


def _corrected(left: float, estimated: float, elapsed: float) -> float:
    """Scale the arithmetic by what this start has seen: `estimated` seconds of work took `elapsed`."""
    return left * elapsed / estimated if estimated > 300 else left


def _estimate(plan: Plan) -> float:
    cells = sum(capacity.estimate_cell_s(load, Shape.parse(shape)) for load, shape in plan.cells)
    protocol = plan.loads[0].protocol
    idle = protocol["settle_seconds"] + protocol["idle_seconds"]
    return idle + cells + sum(capacity.estimate_load_s(load) for load in plan.loads)


def show_plan(names: list[str]) -> int:
    plan = config.build_plan(names)
    for name in names:
        suite = config.suites()["suites"][name]
        loads = [load for load in plan.loads if load.suite == name]
        minutes = _estimate(Plan([name], loads, [])) / 60
        cells = sum(len(load.shapes) for load in loads)
        print(f"{name}: {cells} cells, about {minutes:.0f} min (estimate)\n  {suite['about']}")
        for load in loads:
            offload = f", {load.offload_gib:g} GiB offloaded" if load.offload_gib else ""
            print(f"  {load.model} {load.precision}{offload}: {' '.join(load.shapes)}")
        for item in plan.skipped:
            if item["cell"].startswith(f"{name}__"):
                print(f"  skipped {item['cell'].split('__', 1)[1]}: {item['reason']}")
        print()
    keys = config.checkpoints_for(names)
    size = sum(map(config.checkpoint_bytes, keys)) / 1e9
    missing = sum(map(config.checkpoint_bytes, doctor.missing_checkpoints(names))) / 1e9
    print(
        f"Total: {len(plan.cells)} cells, {len(plan.skipped)} skipped, about {_estimate(plan) / 3600:.1f} h."
    )
    print("Times are estimates from arithmetic, not measurements. Downloads are not included.")
    print(f"Checkpoints: {size:.0f} GB, of which {missing:.0f} GB still to download.")
    return 0


def _as_interrupt(signum, frame) -> None:
    raise KeyboardInterrupt


def _prepare(names: list[str], server_power: bool):
    """Everything that must be right before a real run. Returns the GPU."""
    gpu = telemetry.Gpu()
    if server_power and not telemetry.ask_for_sudo():
        raise UserError("sudo is needed to read the server's power. Without it, add --no-server-power.")
    if not doctor.show(doctor.run_checks(names, gpu, server_power)):
        raise UserError("Fix the lines marked FAIL, then try again.")
    if _version("vllm") is None:
        raise UserError("vLLM is not installed. Run: ./setup.sh")
    missing = doctor.missing_checkpoints(names)
    if missing:
        suite = "" if names == config.suite_names(None) else f" --suite {','.join(names)}"
        raise UserError(f"Missing checkpoints: {', '.join(missing)}. Run: ./bench download{suite}")
    return gpu


def _new_run_dir(root: Path, ending: str) -> Path:
    host = re.sub(r"[^A-Za-z0-9-]+", "-", socket.gethostname().split(".")[0])
    while True:
        path = root / f"{dt.datetime.now(dt.UTC):%Y%m%dT%H%M%SZ}_{host}{ending}"
        try:
            (path / "cells").mkdir(parents=True)
            return path
        except FileExistsError:  # another run took this second
            time.sleep(0.2)


def _warn_without_tmux() -> None:
    if os.environ.get("SSH_CONNECTION") and not (os.environ.get("TMUX") or os.environ.get("STY")):
        print("Warning: not inside tmux. If your connection drops, the run stops.")
        print("To be safe, press Ctrl-C, type: tmux new -A -s bench   and start again there.\n", flush=True)


def start(names: list[str], *, fake: bool, server_power: bool, resume: str | None = None) -> Path:
    """Run a campaign, or resume one (`resume` is its name, or "" for the newest). Returns its directory."""
    signal.signal(signal.SIGTERM, _as_interrupt)
    signal.signal(signal.SIGHUP, _as_interrupt)
    _warn_without_tmux()
    run_dir = None
    if resume is not None:
        run_dir = find_run(resume, fake) if resume else _run_to_resume(fake)
        plan = Plan.from_dict(json.loads((run_dir / "plan.json").read_text()))
        names = plan.suites
        print(f"Resuming {run_dir.name}")
        if "no_server_power" in json.loads((run_dir / "environment.json").read_text()):
            server_power = False
            print("Without server power, as before")
    if fake:
        from .fake_engine import PROTOCOL, FakeGpu

        print("FAKE run: no GPU, no vLLM. The numbers mean nothing.")
        gpu = FakeGpu()
        node, reason = None, "fake run"
    else:
        gpu = _prepare(names, server_power)
        node, reason = doctor.numa_node(gpu)

    if run_dir is None:
        plan = config.build_plan(names, PROTOCOL if fake else None)
        run_dir = _new_run_dir(results_root(fake), "_smoke" if names == ["smoke"] else "")
        env = environment(gpu, plan, node, reason, fake)
        write_json(run_dir / "plan.json", {"fake": fake, **plan.to_dict()})
        write_json(run_dir / "environment.json", env)
    else:
        env = json.loads((run_dir / "environment.json").read_text())
        now = environment(gpu, plan, node, reason, fake)
        for key in ("gpu", "versions", "git_commit"):
            old, new = env[key], now[key]
            if key == "gpu":  # the current link width is a reading, not part of the machine's identity
                old, new = ({k: v for k, v in x.items() if k != "pcie_width_now"} for x in (old, new))
            if old != new:
                env["events"].append(f"resumed with a different {key}: {new}")
                print(f"Warning: {key} changed since this run was started")
        old_idle = "; the idle power is still that of the first start" if "empty" in env["idle"] else ""
        env["events"].append(f"resumed at {now['created_utc']}{old_idle}")

    campaign = Campaign(run_dir, plan, gpu, fake, env)
    pending = sum(len(campaign.pending(load)) for load in plan.loads)
    print(f"{pending} of {len(plan.cells)} cells to run. Results: {run_dir.relative_to(ROOT)}\n", flush=True)
    if pending:
        campaign.run(server_power)
    shutil.rmtree(run_dir / "fake-bin", ignore_errors=True)
    return run_dir


def finish_run(run_dir: Path, fake: bool) -> int:
    rows, _ = metrics.compute(run_dir)
    failed = [r for r in rows if r["status"] != "ok"]
    print(f"\n{len(rows) - len(failed)} of {len(rows)} cells finished. Report: "
          f"{run_dir.relative_to(ROOT)}/report.md")  # fmt: skip
    if failed:
        for row in failed:
            print(f"  not measured: {row['cell']}: {row['warnings']}")
        print(f"Try these again with: ./bench run --resume {run_dir.name}{' --fake' if fake else ''}")
    print(f"Next: ./bench pack {run_dir.name}{' --fake' if fake else ''}")
    return 0


def smoke_verdict(run_dir: Path) -> int:
    """Says in plain words whether each risky path works on this server."""
    rows, _ = metrics.compute(run_dir)
    ok = [r for r in rows if r["status"] == "ok"]
    offloaded = [r for r in ok if r["weights_in_host_bytes"]]
    env = json.loads((run_dir / "environment.json").read_text())

    def every(column: str) -> bool:
        return bool(ok) and all(r[column] is not None for r in ok)

    def damaged(row: dict) -> bool:
        return "output tokens differ" in row["warnings"] or "repeats one or two" in row["warnings"]

    numa_text, numa_good = f"no binding: {env['numa']['reason']}", True
    if env["numa"]["node"] is not None:
        shares = []
        for row in ok:
            cell = json.loads((run_dir / "cells" / row["cell"] / "cell.json").read_text())
            if cell["engine"]["numa"]:
                shares.append(cell["engine"]["numa"]["local_share"])
        numa_good = bool(shares) and all(s is not None and s >= 0.9 for s in shares)
        numa_text = f"memory on node {env['numa']['node']}, in {len(shares)} of {len(ok)} cells"
    no_power = "no_server_power" in env
    per_token = [r for r in offloaded if r["pcie_bytes_per_output_token_measured"] is not None]
    matches = bool(per_token) and not any(metrics.TRAFFIC_MISMATCH in r["warnings"] for r in per_token)
    traffic = "PCIe traffic matches the weights in host RAM"
    checks = [
        (len(ok) == len(rows), f"{len(ok)} of {len(rows)} cells finished"),
        (bool(offloaded) and not any(map(damaged, offloaded)), "INT8 with weights in host RAM, same output"),
        (every("gpu_avg_power_w"), "GPU energy counter"),
        (every("server_avg_power_w") or no_power, "server power"),
        (every("pcie_gbps_measured"), "PCIe traffic counters"),
        (matches, traffic),
        (numa_good, numa_text),
    ]
    print("\nSmoke test")
    for good, text in checks:
        skipped = no_power and text == "server power"
        print(f"  {'skip' if skipped else 'ok' if good else 'FAIL':<5}{text}")
    for row in rows:
        if row["status"] != "ok":
            print(f"       {row['cell']}: {row['warnings']}")
    path = run_dir.relative_to(ROOT)
    if all(good for good, _ in checks):
        print(f"\nEverything works. Details: {path}/report.md")
        print("Next, open a window that survives a lost connection:\n  tmux new -A -s bench")
        print("and in it, get the other models:\n  ./bench download")
        return 0
    print(f"\nSomething needs a look. Details: {path}/report.md and {path}/logs/")
    print(f"To send it: ./bench pack {run_dir.name}{' --fake' if env['fake'] else ''}")
    return 1
