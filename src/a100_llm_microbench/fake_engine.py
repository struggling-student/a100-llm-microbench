"""Stand-ins for vLLM, NVML and the BMC, to test the pipeline without a GPU. Their numbers mean nothing.

Constant power (GPU 200 W, server 500 W) makes the energy results easy to check by hand.
A100_BENCH_FAKE_FAULTS asks for faults, separated by commas: load-fail=ID, crash=ID, merge=ID, uva-fail=ID,
no-pcie, no-energy, no-offload (reported, but no PCIe traffic). ID is any part of a load or cell ID.
"""

from __future__ import annotations

import asyncio
import os
import sys
import time
from pathlib import Path

from .engine import Item

GPU_WATTS, SERVER_WATTS = 200.0, 500
PROTOCOL = {
    "warmup_min_seconds": 0.02,
    "window_min_requests": 3,
    "window_min_seconds": 0.3,
    "idle_seconds": 1.5,
    "settle_seconds": 0,
}


def fault(name: str, target: str = "") -> bool:
    for item in os.environ.get("A100_BENCH_FAKE_FAULTS", "").split(","):
        key, _, value = item.partition("=")
        if key == name and value in target:
            return True
    return False


class FakeEngine:
    def __init__(self, load: dict, args: dict) -> None:
        self.load, self.args = load, args

    async def start(self) -> dict:
        prefetch = self.args.get("offload_backend") == "prefetch"
        if fault("load-fail", self.load["id"]) or (fault("uva-fail", self.load["id"]) and not prefetch):
            raise RuntimeError("fake load failure")
        offloaded = int(min(self.load["offload_gib"] * 2**30, self.load["weight_bytes"]))
        return {
            "vllm": "fake", "executor": "uni", "async_scheduling": True, "pid": os.getpid(),
            "model_dtype": self.load["dtype"], "kv_dtype": "fake", "attention_backend": "FAKE",
            "quantized_kernel": None, "offload_backend": self.args.get("offload_backend"),
            "weight_bytes": self.load["weight_bytes"], "offloaded_bytes": offloaded,
            "uva_bytes_requested": None if prefetch or not offloaded else offloaded,
            "pinned_host_memory": True,
            "kv_cache_memory_bytes": self.load["kv_cache_memory_bytes"], "prefix_caching": False,
            "kv_blocks": self.load["kv_cache_memory_bytes"] // (64 * self.load["kv_bytes_per_token"]),
            "kv_block_tokens": 64, "enforce_eager": self.load["enforce_eager"],
            "max_num_batched_tokens": self.args["max_num_batched_tokens"],
        }  # fmt: skip

    async def stream(self, request_id: str, ids: list[int], max_tokens: int):
        if fault("crash", request_id):
            os._exit(42)
        await asyncio.sleep(0.002 + len(ids) * 1e-7)
        offloaded = int(min(self.load["offload_gib"] * 2**30, self.load["weight_bytes"]))
        offloaded = 0 if fault("no-offload") else offloaded
        FakeGpu.received_bytes += offloaded * (-(-len(ids) // self.args["max_num_batched_tokens"]) - 1)
        left, first = max_tokens, True
        while left:
            size = 2 if fault("merge", request_id) and not first and left >= 2 else 1
            now = time.monotonic_ns()
            FakeGpu.received_bytes += offloaded * size
            yield Item(now, [(max_tokens - left + k) % 1000 for k in range(size)], 0, now / 1e9, now / 1e9)
            left, first = left - size, False
            await asyncio.sleep(0)

    async def close(self) -> None:
        pass


class FakeGpu:
    """Constant power, so energy is power times the clock."""

    name, index, count = "FAKE A100-PCIE-40GB", 0, 1
    received_bytes = 0  # one full pass over the offloaded weights per step, added by FakeEngine

    def __init__(self) -> None:
        self.unsupported: dict[str, str] = {}

    def memory_used_bytes(self) -> int:
        return 0

    def memory_total_bytes(self) -> int:
        return 40 * 2**30

    def energy_mj(self) -> int | None:
        if fault("no-energy"):
            self.unsupported["energy counter"] = "Not Supported"
            return None
        return int(time.time() * GPU_WATTS * 1000)

    def pcie_bytes(self) -> tuple[int | None, int | None]:
        if fault("no-pcie"):
            self.unsupported["PCIe byte counters"] = "Not Supported"
            return None, None
        return 0, FakeGpu.received_bytes

    def sample(self) -> dict:
        tx, rx = self.pcie_bytes()
        return {
            "power_w": GPU_WATTS, "memory_used_mib": 30000, "gpu_util_pct": 90, "mem_util_pct": 50,
            "sm_mhz": 1410, "mem_mhz": 1215, "temp_c": 50, "throttle_reasons": 0, "pcie_gen": 4,
            "pcie_width": 16, "pcie_tx_kbps": None, "pcie_rx_kbps": None,
            "energy_mj": self.energy_mj(), "pcie_tx_bytes": tx, "pcie_rx_bytes": rx,
        }  # fmt: skip

    def processes(self, index: int | None = None) -> list[int]:
        return []

    def mig_enabled(self) -> bool:
        return False

    def bus_id(self) -> str:
        return "0000:00:00.0"

    def driver_version(self) -> str:
        return "fake"

    def info(self) -> dict:
        return {
            "name": self.name, "index": 0, "gpus_in_server": 1, "bus_id": self.bus_id(), "driver": "fake",
            "memory_total_bytes": self.memory_total_bytes(), "power_limit_w": 250.0, "persistence_mode": True,
            "ecc_enabled": True, "max_sm_mhz": 1410, "pcie_gen_max_gpu": 4, "pcie_gen_max_system": 4,
            "pcie_width_max": 16, "pcie_width_now": 16,
        }  # fmt: skip


def node_power_command(folder: Path) -> tuple[list[str], dict]:
    """The real sampler script with a stub ipmitool where bash is new enough, else a small Python copy."""
    import subprocess

    from .config import ROOT

    stub = folder / "fake-bin"
    stub.mkdir(exist_ok=True)
    tool = stub / "ipmitool"
    tool.write_text(f"#!/bin/sh\necho '    Instantaneous power reading:  {SERVER_WATTS} Watts'\n")
    tool.chmod(0o755)
    env = {**os.environ, "PATH": f"{stub}:{os.environ['PATH']}"}
    modern = subprocess.run(["bash", "-c", "((BASH_VERSINFO[0] >= 5))"]).returncode == 0
    if modern:
        return [str(ROOT / "scripts" / "node_power.sh")], env
    return [sys.executable, "-m", "a100_llm_microbench.fake_engine"], env


def _python_sampler() -> None:
    import select

    print("epoch,power_w", flush=True)
    while True:
        print(f"{time.time():.6f},{SERVER_WATTS}", flush=True)
        if select.select([sys.stdin], [], [], 0.5)[0]:
            return


if __name__ == "__main__":
    _python_sampler()
