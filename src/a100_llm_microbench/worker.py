"""One engine process: loads one model once and measures all its shapes.

Started by campaign.py as `python -m a100_llm_microbench.worker JOB EVENT_FD`. It reports over a pipe, one
JSON line per event. Its standard input is a pipe held by the campaign: when that closes, the whole process
group is killed, so no engine survives the campaign.
"""

from __future__ import annotations

import asyncio
import gc
import gzip
import hashlib
import json
import os
import signal
import statistics
import sys
import threading
import time
import traceback
from pathlib import Path

from . import config, metrics, telemetry
from .config import write_json
from .engine import VllmEngine, engine_args


def median(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def _die_with_parent() -> None:
    def watch() -> None:
        while os.read(0, 1):
            pass
        os.killpg(0, signal.SIGKILL)

    threading.Thread(target=watch, daemon=True).start()


async def run_request(engine, request_id: str, ids: list[int], output_tokens: int) -> dict:
    """One request. Timestamps are taken when items arrive and are never spread or interpolated."""
    stream = engine.stream(request_id, ids, output_tokens)
    stamps: list[int] = []
    counts: list[int] = []
    tokens: list[int] = []
    cached = 0
    engine_first = engine_last = None
    submit = time.monotonic_ns()
    async for item in stream:
        cached = max(cached, item.cached_tokens or 0)
        if not item.token_ids:
            continue
        stamps.append(item.t_ns)
        counts.append(len(item.token_ids))
        tokens.extend(item.token_ids)
        engine_first = engine_first or item.engine_first_ts
        engine_last = item.engine_last_ts or engine_last
    return {
        "submit_ns": submit,
        "token_ns": stamps,
        "tokens_per_item": counts,
        "cached_tokens": cached,
        "engine_first_token_s": engine_first,
        "engine_last_token_s": engine_last,
        "token_ids": tokens,
    }


def check_request(request: dict, output_tokens: int) -> None:
    if len(request["token_ids"]) != output_tokens:
        raise RuntimeError(f"got {len(request['token_ids'])} tokens instead of {output_tokens}")
    if request["cached_tokens"]:
        raise RuntimeError(f"{request['cached_tokens']} prompt tokens came from a cache; caching must be off")


async def run_cell(engine, gpu, load: config.Load, shape: str) -> tuple[dict, list[dict]]:
    """Warm up, then repeat the same request back to back. Nothing is written until the window has closed."""
    size, protocol = config.Shape.parse(shape), load.protocol
    ids = config.prompt(size.input_tokens)
    cell = load.cell_id(shape)

    warmup_epoch, began, warmups = time.time(), time.monotonic(), 0
    while (
        warmups < protocol["warmup_min_requests"] or time.monotonic() - began < protocol["warmup_min_seconds"]
    ):
        check_request(
            await run_request(engine, f"{cell}:w{warmups}", ids, size.output_tokens), size.output_tokens
        )
        warmups += 1

    requests: list[dict] = []
    gc.collect()
    gc.disable()
    try:
        pcie_start = gpu.pcie_bytes()
        energy_start = gpu.energy_mj()
        start_epoch, start = time.time(), time.monotonic()
        while (
            len(requests) < protocol["window_min_requests"]
            or time.monotonic() - start < protocol["window_min_seconds"]
        ):
            requests.append(await run_request(engine, f"{cell}:{len(requests)}", ids, size.output_tokens))
        end, end_epoch = time.monotonic(), time.time()
        energy_end = gpu.energy_mj()
        pcie_end = gpu.pcie_bytes()
    finally:
        gc.enable()

    for request in requests:
        check_request(request, size.output_tokens)
    window = {
        "warmup_epoch": warmup_epoch,
        "start_epoch": start_epoch,
        "end_epoch": end_epoch,
        "seconds": end - start,
        "warmup_requests": warmups,
        "requests": len(requests),
        "gpu_energy_mj": [energy_start, energy_end],
        "pcie_tx_bytes": [pcie_start[0], pcie_end[0]],
        "pcie_rx_bytes": [pcie_start[1], pcie_end[1]],
    }
    return window, requests


def save_requests(path: Path, requests: list[dict]) -> dict:
    """All timestamps. Token IDs are kept once per distinct output, and as a hash for every request."""
    outputs: dict[str, list[int]] = {}
    with gzip.open(path, "wt", compresslevel=5) as handle:
        for i, request in enumerate(requests):
            ids = request["token_ids"]
            digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()[:16]
            row = {"i": i, **request, "output": digest}
            if digest in outputs:
                del row["token_ids"]
            outputs[digest] = ids
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    first = requests[0]["token_ids"]
    return {"distinct_outputs": len(outputs), "distinct_tokens": len(set(first)), "first_tokens": first[:64]}


def numa_report(
    node: int | None, pid: int, before: dict | None, offloaded: int
) -> tuple[dict | None, list[str]]:
    """Where memory landed. The driver's pinned memory only shows in the node's own total."""
    if node is None:
        return None, []
    warnings = []
    by_node = telemetry.process_memory_by_node(pid)
    after = telemetry.node_memory(node)
    total = sum(by_node.values())
    share = by_node.get(node, 0) / total if total else None
    if share is None:
        warnings.append("could not read where the engine's memory is")
    elif share < 0.9:
        warnings.append(f"only {share:.0%} of the engine's private memory is on NUMA node {node}")
    growth = after["used"] - before["used"] if after and before else None
    if offloaded and growth is not None and growth < 0.8 * offloaded:
        warnings.append(
            f"NUMA node {node} grew by {growth / 1e9:.1f} GB for {offloaded / 1e9:.1f} GB of offloaded "
            "weights, so part of them may be on the other node"
        )
    return {
        "node": node,
        "engine_private_bytes_by_node": {str(k): v for k, v in by_node.items()},
        "local_share": share,
        "node_used_growth_bytes": growth,
    }, warnings


async def run(job: dict, emit) -> None:
    load = config.Load(**job["load"])
    fake, node = job["fake"], job["numa_node"]
    args = engine_args(job["load"], job["model_path"], node, prefetch=job["prefetch"])
    if fake:
        from .fake_engine import FakeEngine, FakeGpu

        gpu, engine = FakeGpu(), FakeEngine(job["load"], args)
    else:
        gpu, engine = telemetry.Gpu(), VllmEngine(args)

    before = telemetry.node_memory(node) if node is not None else None
    began = time.monotonic()
    try:
        info = await engine.start()
        info["load_seconds"] = round(time.monotonic() - began, 1)
        numa, warnings = numa_report(node, info["pid"], before, info["offloaded_bytes"])
        info["numa"] = numa
        if info["executor"] != "uni":
            warnings.append(f"vLLM used the {info['executor']} executor, whose queue can delay tokens")
        requested = info["uva_bytes_requested"]
        if requested and abs(info["offloaded_bytes"] - requested) > 0.02 * requested:
            warnings.append(
                f"vLLM offloaded {requested / 1e9:.2f} GB but {info['offloaded_bytes'] / 1e9:.2f} GB is in "
                "host RAM after loading"
            )
        if load.offload_gib and not info["offloaded_bytes"]:
            raise RuntimeError("offload was requested but no weight is in host RAM")
        emit({"event": "loaded", "seconds": info["load_seconds"], "attention": info["attention_backend"]})

        if load.idle_with_engine and job["idle_with_engine"]:
            await asyncio.sleep(min(5, load.protocol["idle_seconds"] / 2))  # let the GPU settle after loading
            idle = {"start_epoch": time.time(), "gpu_energy_mj": [gpu.energy_mj(), None]}
            await asyncio.sleep(load.protocol["idle_seconds"])
            idle["gpu_energy_mj"][1] = gpu.energy_mj()
            idle["end_epoch"] = time.time()
            emit({"event": "idle", "idle": idle})

        for shape in job["shapes"]:
            cell = load.cell_id(shape)
            emit({"event": "start", "cell": cell})
            size = config.Shape.parse(shape)
            window, requests = await run_cell(engine, gpu, load, shape)
            folder = Path(job["run_dir"]) / "cells" / cell
            folder.mkdir(parents=True, exist_ok=True)
            outputs = save_requests(folder / "requests.jsonl.gz", requests)
            write_json(
                folder / "cell.json",
                {
                    "cell": cell, "status": "ok", "fake": fake, "suite": load.suite, "model": load.model,
                    "precision": load.precision, "input_tokens": size.input_tokens,
                    "output_tokens": size.output_tokens, "offload_gib": load.offload_gib,
                    "load": load.id, "load_instance": job["instance"], "window": window, "outputs": outputs,
                    "kv_bytes_per_token": load.kv_bytes_per_token, "read_bytes": load.read_bytes,
                    "expected_weight_bytes": load.weight_bytes, "engine": info,
                    "engine_args": {**args, "model": Path(args["model"]).name},
                    "load_warnings": warnings, "unsupported_counters": gpu.unsupported,
                },
            )  # fmt: skip
            each = [metrics.request_metrics(r, size.input_tokens, size.output_tokens) for r in requests]
            emit({
                "event": "done", "cell": cell, "requests": len(requests),
                "ttft_s": median([m["ttft_s"] for m in each if "ttft_s" in m]),
                "decode_tps": median([m["decode_tps"] for m in each if "decode_tps" in m]),
            })  # fmt: skip
    finally:
        await engine.close()


def main() -> int:
    job = json.loads(Path(sys.argv[1]).read_text())
    events = os.fdopen(int(sys.argv[2]), "w", buffering=1)
    _die_with_parent()

    def emit(event: dict) -> None:
        events.write(json.dumps(event) + "\n")

    try:
        asyncio.run(run(job, emit))
    except Exception as exc:
        traceback.print_exc()
        emit({"event": "error", "message": f"{type(exc).__name__}: {str(exc).strip()[:400]}"})
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
