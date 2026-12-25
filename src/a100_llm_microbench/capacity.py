"""Memory arithmetic: what fits in the GPU, and a rough time estimate for the plan."""

from __future__ import annotations

import math

GIB = 1024**3
GPU_BYTES = int(22.5 * GIB)  # Quadro RTX 6000: 24 GB, of which ECC keeps 1.5 GiB
USABLE_FRACTION = 0.92  # vLLM's own default share of the GPU
WORKSPACE_BYTES = 2_500_000_000  # activations of an 8192-token FP32 prefill, CUDA context, fragmentation
HBM_PEAK_GBPS = 624  # GDDR6, 384 bit at the 13 Gbit/s this card reports (6501 MHz)

# Only for the printed time estimate. Arithmetic, not measurements.
_HBM_EFFICIENCY = 0.5
_PCIE_BYTES_PER_S = 12e9  # gen 3 x16
_FLOPS = 1.0e13
_STEP_OVERHEAD_S = 0.002
_LOAD_FIXED_S = 75
_LOAD_BYTES_PER_S = 1.5e9


def kv_bytes_per_token(model: dict, precision: dict) -> int:
    return 2 * model["layers"] * model["kv_heads"] * model["head_dim"] * precision["kv_dtype_bytes"]


def why_too_big(weight_bytes: int, offload_gib: float, kv_bytes: int) -> str | None:
    """None if weights on the GPU, KV cache and workspace fit, else the reason in one line."""
    on_gpu = weight_bytes - min(offload_gib * GIB, weight_bytes)
    usable = GPU_BYTES * USABLE_FRACTION
    need = on_gpu + kv_bytes + WORKSPACE_BYTES
    if need <= usable:
        return None
    return (
        f"needs {need / 1e9:.1f} GB (weights {on_gpu / 1e9:.1f}, KV cache {kv_bytes / 1e9:.1f}, "
        f"workspace {WORKSPACE_BYTES / 1e9:.1f}), {usable / 1e9:.1f} GB usable"
    )


def estimate_request_s(load, shape) -> float:
    offloaded = min(load.offload_gib * GIB, load.weight_bytes)
    bytes_per_param = {"fp32": 4, "fp16": 2, "int8": 1}[load.precision]
    transfer = offloaded / _PCIE_BYTES_PER_S
    prefill = 2 * load.read_bytes / bytes_per_param * shape.input_tokens / _FLOPS
    passes = math.ceil(shape.input_tokens / 8192)
    step = (load.read_bytes - offloaded) / (HBM_PEAK_GBPS * 1e9 * _HBM_EFFICIENCY)
    return (
        prefill
        + passes * (transfer + _STEP_OVERHEAD_S)
        + (shape.output_tokens - 1) * (step + transfer + _STEP_OVERHEAD_S)
    )


def estimate_cell_s(load, shape) -> float:
    one, p = estimate_request_s(load, shape), load.protocol
    warmup = max(p["warmup_min_requests"] * one, p["warmup_min_seconds"])
    return warmup + max(p["window_min_requests"] * one, p["window_min_seconds"] + one / 2)


def estimate_load_s(load) -> float:
    idle = load.protocol["idle_seconds"] if load.idle_with_engine else 0
    return _LOAD_FIXED_S + load.weight_bytes / _LOAD_BYTES_PER_S + idle
