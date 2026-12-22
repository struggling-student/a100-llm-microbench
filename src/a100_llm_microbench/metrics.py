"""Every number in summary.csv, computed only from the raw files of a run. Definitions: docs/metrics.md."""

from __future__ import annotations

import csv
import gzip
import itertools
import json
import math
import statistics
from pathlib import Path

from . import capacity, energy
from .config import Plan, write_json
from .telemetry import THROTTLE_BITS, Series

CV_LIMIT = 0.05
UNCHANGED_LIMIT_S = 10  # a server power reading that stays the same this long is suspect
SLOW_REFRESH_S = 5
IDLE_DRIFT_LIMIT = 0.03
PCIE_GBPS_PER_LANE = {1: 0.25, 2: 0.5, 3: 0.985, 4: 1.969, 5: 3.938}
TRAFFIC_MISMATCH = "PCIe traffic does not match the weights in host RAM"
LATENCIES = ["ttft_s", "prefill_tps", "decode_tps", "itl_p50_s", "itl_p99_s", "e2e_s"]
ENERGIES = [
    f"{who}_{what}"
    for who in ("gpu", "server")
    for what in (
        "avg_power_w", "energy_per_request_j", "energy_per_request_net_j", "j_per_prompt_token",
        "j_per_prompt_token_net", "j_per_output_token", "j_per_output_token_net",
    )
]  # fmt: skip
COLUMNS = [
    "cell", "status", "suite", "model", "precision", "input_tokens", "output_tokens", "offload_gib",
    "offload_backend", "attention_backend", "eager", "requests", "window_s", "busy_fraction",
    *[f"{m}{s}" for m in LATENCIES for s in ("", "_min", "_max", "_cv")],
    "merged_requests", *ENERGIES, "host_power_w",
    "weights_on_gpu_bytes", "weights_in_host_bytes", "kv_cache_bytes", "gpu_memory_peak_bytes",
    "hbm_read_gbps_nominal", "hbm_fraction_of_peak_nominal", "pcie_bytes_per_step_nominal",
    "pcie_bytes_per_step_measured", "pcie_bytes_per_output_token_measured", "pcie_gbps_measured",
    "pcie_source",
    "pcie_gen", "pcie_width", "sm_mhz_mean", "temp_c_max", "throttle", "cv_flag", "warnings", "null_reasons",
]  # fmt: skip


def percentile(values: list[float], q: float) -> float:
    """Linear interpolation between closest ranks, numpy's default."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def request_metrics(request: dict, prompt_tokens: int, output_tokens: int) -> dict:
    submit, stamps, counts = request["submit_ns"], request["token_ns"], request["tokens_per_item"]
    merged = any(c > 1 for c in counts)
    first, last = stamps[0], stamps[-1]
    out: dict = {"e2e_s": (last - submit) / 1e9, "merged": merged}
    if counts[0] == 1:
        out["ttft_s"] = (first - submit) / 1e9
        out["prefill_tps"] = prompt_tokens / out["ttft_s"]
        if output_tokens > 1:
            out["decode_tps"] = (output_tokens - 1) / ((last - first) / 1e9)
    if output_tokens > 1 and not merged:
        gaps = [(b - a) / 1e9 for a, b in itertools.pairwise(stamps)]
        out["itl_p50_s"], out["itl_p99_s"] = percentile(gaps, 0.5), percentile(gaps, 0.99)
    return out


def spread(values: list[float]) -> dict:
    mean = statistics.fmean(values)
    cv = statistics.stdev(values) / mean if len(values) > 1 and mean else None
    return {"": statistics.median(values), "_min": min(values), "_max": max(values), "_cv": cv}


class Row(dict):
    """One line of summary.csv. A missing value always comes with a reason."""

    def __init__(self, **values) -> None:
        super().__init__(values)
        self.reasons: dict[str, str] = {}
        self.notes: list[str] = []

    def put(self, name: str, value, reason: str | None = None) -> None:
        self[name] = value
        if value is None:
            self.reasons[name] = reason or "not available"

    def finish(self) -> dict:
        self["warnings"] = "; ".join(dict.fromkeys(self.notes))
        grouped: dict[str, list[str]] = {}
        for name, reason in self.reasons.items():
            grouped.setdefault(reason, []).append(name)
        self["null_reasons"] = "; ".join(f"{', '.join(names)}: {why}" for why, names in grouped.items())
        return {name: self.get(name) for name in COLUMNS}


def window_energy(window: dict, node_t: list, node_w: list, no_server: str | None) -> dict:
    """Joules of the GPU (its own counter) and of the server (integrated samples) over one window."""
    start, end = window["start_epoch"], window["end_epoch"]
    a, b = window["gpu_energy_mj"]
    if a is None or b is None:
        gpu, why = None, "the GPU has no energy counter"
    elif b < a:
        gpu, why = None, "the GPU energy counter went backwards"
    else:
        gpu, why = (b - a) / 1000, None
    server, server_why = energy.integrate(node_t, node_w, start, end)
    if server is None and no_server:
        server_why = no_server
    return {
        "seconds": end - start,
        "gpu": gpu,
        "gpu_reason": why,
        "server": server,
        "server_reason": server_why,
    }


def idle_power(idle: dict | None, node_t: list, node_w: list, no_server: str | None) -> dict:
    if not idle:
        return {"gpu": None, "server": None, "reason": "no idle baseline", "warning": None}
    joules = window_energy(idle, node_t, node_w, no_server)
    start, end = idle["start_epoch"], idle["end_epoch"]
    middle = (start + end) / 2
    halves = [energy.integrate(node_t, node_w, a, b)[0] for a, b in ((start, middle), (middle, end))]
    warning = None
    if None not in halves and abs(halves[1] - halves[0]) > IDLE_DRIFT_LIMIT * halves[0]:
        first, second = (h / (middle - start) for h in halves)
        warning = f"idle power was not steady ({first:.0f} W, then {second:.0f} W), so net values are shifted"
    return {
        who: None if joules[who] is None else joules[who] / joules["seconds"] for who in ("gpu", "server")
    } | {"reason": "no idle baseline", "warning": warning}


def _latency(row: Row, requests: list[dict], p: int, n: int) -> None:
    per_request = [request_metrics(r, p, n) for r in requests]
    merged = sum(r["merged"] for r in per_request)
    row["merged_requests"] = merged
    if merged:
        row.notes.append(f"{merged} of {len(requests)} requests had stream items with several tokens")
    for name in LATENCIES:
        values = [r[name] for r in per_request if name in r]
        if values:
            for suffix, value in spread(values).items():
                row.put(name + suffix, value, "a single value")
        elif n == 1 and name in ("decode_tps", "itl_p50_s", "itl_p99_s"):
            row.put(name, None, "one output token")
        else:
            row.put(name, None, "merged stream items")
    flagged = [m for m in ("ttft_s", "decode_tps") if (row.get(f"{m}_cv") or 0) > CV_LIMIT]
    row["cv_flag"] = bool(flagged)
    for name in flagged:
        row.notes.append(f"{name} varies by {row[f'{name}_cv']:.0%} (coefficient of variation)")


def _telemetry(row: Row, samples: list[dict]) -> None:
    def seen(name: str) -> list[float]:
        return [s[name] for s in samples if s.get(name) is not None]

    why = "no GPU sample in the window"
    memory, clocks, temps = seen("memory_used_mib"), seen("sm_mhz"), seen("temp_c")
    row.put("gpu_memory_peak_bytes", max(memory) * 2**20 if memory else None, why)
    row.put("sm_mhz_mean", statistics.fmean(clocks) if clocks else None, why)
    row.put("temp_c_max", max(temps, default=None), why)
    row.put("pcie_gen", max(seen("pcie_gen"), default=None), why)
    row.put("pcie_width", max(seen("pcie_width"), default=None), why)
    bits = 0
    for value in seen("throttle_reasons"):
        bits |= int(value)
    row["throttle"] = ", ".join(name for bit, name in THROTTLE_BITS.items() if bits & bit)
    if row["throttle"]:
        row.notes.append(f"clocks were limited: {row['throttle']}")


def _pcie(row: Row, cell: dict, samples: list[dict], passes: int) -> None:
    """Host-to-GPU traffic: the byte counter, unless it is missing or contradicts the sampled throughput."""
    window = cell["window"]
    a, b = window["pcie_rx_bytes"]
    counted = (b - a) / window["seconds"] / 1e9 if a is not None and b is not None and b >= a else None
    rates = [s["pcie_rx_kbps"] for s in samples if s.get("pcie_rx_kbps") is not None]
    sampled = statistics.fmean(rates) / 1e6 if len(rates) >= 5 else None
    value, source = (counted, "byte counter") if counted is not None else (sampled, "sampled throughput")
    if counted is not None and sampled is not None and max(counted, sampled) > 0.5:
        if counted < 0.75 * sampled:
            value, source = sampled, "sampled throughput"
            row.notes.append(
                f"the PCIe byte counter ({counted:.1f} GB/s) is below the samples, so the samples are used"
            )
        elif sampled < 0.75 * counted:
            row.notes.append(f"PCIe: counter {counted:.1f} GB/s, samples {sampled:.1f} GB/s")
    limit = PCIE_GBPS_PER_LANE.get(int(row["pcie_gen"] or 0), math.inf) * (row["pcie_width"] or 0)
    if value is not None and limit and value > 1.05 * limit:
        row.notes.append(f"PCIe traffic of {value:.0f} GB/s is more than the link can carry ({limit:.0f})")
    row.put("pcie_gbps_measured", value, "the GPU has no usable PCIe counter")
    row["pcie_source"] = source if value is not None else None
    row.put(
        "pcie_bytes_per_step_measured",
        None if value is None else value * 1e9 * window["seconds"] / passes,
        "the GPU has no usable PCIe counter",
    )


def cell_row(cell: dict, requests: list[dict], joules: dict, gpu: Series) -> Row:
    """All metrics of a cell except the ones that need other cells or the idle baseline."""
    p, n, window, info = cell["input_tokens"], cell["output_tokens"], cell["window"], cell["engine"]
    row = Row(
        cell=cell["cell"], status="ok", suite=cell["suite"], model=cell["model"], precision=cell["precision"],
        input_tokens=p, output_tokens=n, offload_gib=cell["offload_gib"],
        offload_backend=info["offload_backend"], attention_backend=info["attention_backend"],
        eager=info["enforce_eager"], requests=len(requests), window_s=window["seconds"],
    )  # fmt: skip
    row.notes += cell["load_warnings"]
    row.notes += [f"{name} not supported by this GPU or driver" for name in cell["unsupported_counters"]]
    _latency(row, requests, p, n)
    row["busy_fraction"] = sum(r["token_ns"][-1] - r["submit_ns"] for r in requests) / 1e9 / window["seconds"]
    if row["busy_fraction"] < 0.9:
        row.notes.append(f"requests fill only {row['busy_fraction']:.0%} of the window")
    if abs(joules["seconds"] - window["seconds"]) > 0.05:
        row.notes.append("the system clock was adjusted during the window")

    for who in ("gpu", "server"):
        total, why = joules[who], joules[f"{who}_reason"]
        row.put(f"{who}_avg_power_w", None if total is None else total / joules["seconds"], why)
        row.put(f"{who}_energy_per_request_j", None if total is None else total / len(requests), why)
    if joules["gpu"] is None or joules["server"] is None:
        row.put("host_power_w", None, joules["server_reason"] or joules["gpu_reason"])
    else:
        row["host_power_w"] = row["server_avg_power_w"] - row["gpu_avg_power_w"]
        if row["host_power_w"] <= 0:
            row.notes.append("the server's power is below the GPU's, so one of the two readings is wrong")

    samples = gpu.window(window["start_epoch"], window["end_epoch"])
    _telemetry(row, samples)
    power = [s["power_w"] for s in samples if s.get("power_w") is not None]
    if power and row["gpu_avg_power_w"] is not None:
        sampled = statistics.fmean(power)
        if abs(sampled - row["gpu_avg_power_w"]) > 0.15 * sampled:
            row.notes.append(
                f"GPU power: {row['gpu_avg_power_w']:.0f} W from the counter, {sampled:.0f} W sampled"
            )

    offloaded = info["offloaded_bytes"]
    row["weights_on_gpu_bytes"] = info["weight_bytes"] - offloaded
    row["weights_in_host_bytes"] = offloaded
    if abs(info["weight_bytes"] - cell["expected_weight_bytes"]) > 0.02 * cell["expected_weight_bytes"]:
        row.notes.append(
            f"weights are {info['weight_bytes'] / 1e9:.2f} GB, "
            f"{cell['expected_weight_bytes'] / 1e9:.2f} expected"
        )
    row["kv_cache_bytes"] = info["kv_blocks"] * info["kv_block_tokens"] * cell["kv_bytes_per_token"]

    passes_per_request = math.ceil(p / info["max_num_batched_tokens"]) + n - 1
    row["pcie_bytes_per_step_nominal"] = offloaded
    _pcie(row, cell, samples, passes_per_request * len(requests))
    if row.get("decode_tps") is None:
        why = row.reasons["decode_tps"]
        row.put("hbm_read_gbps_nominal", None, why)
        row.put("hbm_fraction_of_peak_nominal", None, why)
    else:
        # UVA kernels read host RAM directly. Prefetch first copies the weights into GPU memory.
        over_pcie_only = 0 if info["offload_backend"] == "prefetch" else offloaded
        per_step = cell["read_bytes"] - over_pcie_only + cell["kv_bytes_per_token"] * (p + n / 2)
        row["hbm_read_gbps_nominal"] = per_step * row["decode_tps"] / 1e9
        row["hbm_fraction_of_peak_nominal"] = row["hbm_read_gbps_nominal"] / capacity.HBM_PEAK_GBPS
        if row["hbm_fraction_of_peak_nominal"] > 1:
            row.notes.append("the nominal bandwidth is above the GPU's peak, so a speed or a size is wrong")

    outputs = cell["outputs"]
    if outputs["distinct_outputs"] > 1:
        row.notes.append(f"greedy decoding gave {outputs['distinct_outputs']} different outputs")
    if n >= 32 and outputs["distinct_tokens"] <= 2:
        row.notes.append("the output repeats one or two tokens, the model may not have loaded correctly")
    return row


def _net_and_per_token(rows: dict[str, Row], cells: dict[str, dict], idle: dict) -> None:
    for name, row in rows.items():
        cell = cells[name]
        n, p = cell["output_tokens"], cell["input_tokens"]
        for who in ("gpu", "server"):
            gross = row[f"{who}_energy_per_request_j"]
            why = row.reasons.get(f"{who}_energy_per_request_j")
            seconds = cell["window"]["seconds"] / cell["window"]["requests"]
            if gross is None or idle[who] is None:
                row.put(f"{who}_energy_per_request_net_j", None, why or idle["reason"])
            else:
                net = gross - idle[who] * seconds
                row[f"{who}_energy_per_request_net_j"] = net
                if net < 0:
                    row.notes.append(
                        f"{who} net energy is negative, so the idle power is wrong for this cell"
                    )
    for name, row in rows.items():
        cell = cells[name]
        n, p = cell["output_tokens"], cell["input_tokens"]
        single_name = f"{cell['load']}__{p}x1"
        single = rows.get(single_name)
        if n > 1 and single is not None:
            if cells[single_name]["engine"]["offload_backend"] != cell["engine"]["offload_backend"]:
                single = None
            elif cells[single_name]["load_instance"] != cell["load_instance"]:
                row.notes.append("the Px1 cell was measured in another engine process (resumed run)")
        _pcie_per_token(row, cell, single, cells.get(single_name))
        for who in ("gpu", "server"):
            for net in ("", "_net"):
                own = row[f"{who}_energy_per_request{net}_j"]
                why = row.reasons.get(f"{who}_energy_per_request{net}_j")
                prompt, output = f"{who}_j_per_prompt_token{net}", f"{who}_j_per_output_token{net}"
                if n == 1:
                    row.put(prompt, None if own is None else own / p, why)
                    row.put(output, None, "one output token")
                    continue
                row.put(prompt, None, "defined on the Px1 cell")
                base = single[f"{who}_energy_per_request{net}_j"] if single is not None else None
                if own is None or base is None:
                    row.put(output, None, why or "no usable Px1 cell in the same load")
                    continue
                value = energy.per_output_token(own, base, n)
                row[output] = value
                if value < 0:
                    row.notes.append(f"{output} is negative, the difference is below the noise")


def _pcie_per_token(row: Row, cell: dict, single: Row | None, single_cell: dict | None) -> None:
    """PCIe bytes of one decode step, by the same subtraction as energy. Shows if weights really cross."""
    name, n = "pcie_bytes_per_output_token_measured", cell["output_tokens"]
    if n == 1:
        row.put(name, None, "one output token")
        return
    if row["pcie_gbps_measured"] is None or single is None or single["pcie_gbps_measured"] is None:
        row.put(name, None, row.reasons.get("pcie_gbps_measured", "no usable Px1 cell in the same load"))
        return

    def per_request(r: Row, c: dict) -> float:
        return r["pcie_gbps_measured"] * 1e9 * c["window"]["seconds"] / c["window"]["requests"]

    row[name] = energy.per_output_token(per_request(row, cell), per_request(single, single_cell), n)
    nominal = row["pcie_bytes_per_step_nominal"]
    if nominal and not 0.8 <= row[name] / nominal <= 1.3:
        row.notes.append(
            f"{TRAFFIC_MISMATCH}: {row[name] / 1e9:.2f} GB per token, {nominal / 1e9:.2f} expected"
        )


def _server_reading(row: Row, window: dict, node: Series, node_t: list, node_w: list, slow: bool) -> None:
    """A power reading can arrive on time and still be old."""
    if row["server_avg_power_w"] is None:
        return
    still = energy.longest_unchanged_s(node_t, node_w, window["start_epoch"], window["end_epoch"])
    if still > UNCHANGED_LIMIT_S:
        row.notes.append(f"the server's power reading did not change for {still:.0f} s, it may be stuck")
    if slow:
        row.notes.append(f"the server's power reading changes less than every {SLOW_REFRESH_S} s")
    if node.clock_went_back:
        row.notes.append("the system clock went backwards during the run, power may belong to another cell")


def _compare_offload_outputs(rows: dict[str, Row], cells: dict[str, dict]) -> None:
    """Offload moves weights, it must not change results. A mismatch would mean damaged weights."""
    for name, cell in cells.items():
        if not cell["offload_gib"]:
            continue
        key = ("suite", "model", "precision", "input_tokens", "output_tokens")
        for other in cells.values():
            if not other["offload_gib"] and all(other[k] == cell[k] for k in key):
                a, b = cell["outputs"]["first_tokens"], other["outputs"]["first_tokens"]
                if a[:8] != b[:8]:
                    rows[name].notes.append("the first 8 output tokens differ from the run without offload")


def compute(run_dir: Path) -> tuple[list[dict], dict]:
    """Rebuild every cell's metrics from raw data. Returns the rows in plan order and the idle powers."""
    plan = Plan.from_dict(json.loads((run_dir / "plan.json").read_text()))
    environment = json.loads((run_dir / "environment.json").read_text())
    node = Series(run_dir / "node.csv")
    node_t, node_w = node.column("power_w")
    slow = (energy.refresh_interval_s(node_t, node_w) or 0) > SLOW_REFRESH_S
    others = environment["gpu"].get("gpus_in_server", 1) - 1
    gpu = Series(run_dir / "gpu.csv")
    no_server = environment.get("no_server_power")
    idles = environment.get("idle", {})
    idle = {k: idle_power(idles.get(k), node_t, node_w, no_server) for k in ("empty", "engine")}

    cells, rows, failed = {}, {}, {}
    for load, shape in plan.cells:
        name = load.cell_id(shape)
        path = run_dir / "cells" / name / "cell.json"
        cell = (
            json.loads(path.read_text()) if path.exists() else {"status": "missing", "error": "not run yet"}
        )
        if cell["status"] != "ok":
            row = Row(cell=name, status=cell["status"], suite=load.suite, model=load.model,
                      precision=load.precision, input_tokens=int(shape.split("x")[0]),
                      output_tokens=int(shape.split("x")[1]), offload_gib=load.offload_gib)  # fmt: skip
            row.notes.append(cell["error"])
            row.reasons["all metrics"] = f"cell {cell['status']}"
            failed[name] = row
            continue
        with gzip.open(path.with_name("requests.jsonl.gz"), "rt") as handle:
            requests = [json.loads(line) for line in handle]
        joules = window_energy(cell["window"], node_t, node_w, no_server)
        cells[name], rows[name] = cell, cell_row(cell, requests, joules, gpu)
        _server_reading(rows[name], cell["window"], node, node_t, node_w, slow)
        if others > 0 and joules["server"] is not None:
            rows[name].notes.append(f"server and host power include {others} other GPU(s)")
        if idle["empty"]["warning"]:
            rows[name].notes.append(idle["empty"]["warning"])
    _net_and_per_token(rows, cells, idle["empty"])
    _compare_offload_outputs(rows, cells)

    result = []
    for load, shape in plan.cells:
        name = load.cell_id(shape)
        if name in failed:
            result.append(failed[name].finish())
            continue
        done = rows[name].finish()
        result.append(done)
        write_json(run_dir / "cells" / name / "cell.json", {**cells[name], "metrics": done})
    return result, idle


def write_csv(path: Path, rows: list[dict], fake: bool) -> None:
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, [*COLUMNS, "fake"])
        writer.writeheader()
        writer.writerows({**row, "fake": fake} for row in rows)
