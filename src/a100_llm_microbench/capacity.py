"""Memory arithmetic: what fits in the GPU, and a rough time estimate for the plan."""

from __future__ import annotations

import math

from .engine import MAX_BATCHED_TOKENS

GIB = 1024**3
GPU_BYTES = 40 * GIB
USABLE_FRACTION = 0.92  # vLLM's own default share of the GPU
WORKSPACE_BYTES = 2_500_000_000  # activations of an 8192-token FP32 prefill, CUDA context, fragmentation
HBM_PEAK_GBPS = 1555  # A100 40 GB data sheet

# Only for the printed time estimate. Arithmetic, not measurements on an A100.
# The three about host RAM come from a Quadro RTX 6000 (PCIe gen 3), which read offloaded weights at 3.4 GB/s:
# doubled here for gen 4. A prefill reads them about once per 200 prompt tokens.
_HBM_EFFICIENCY = 0.5
_HOST_READ_BYTES_PER_S = 7e9
_PROMPT_TOKENS_PER_READ = 200
_PIN_BYTES_PER_S = 0.25e9
_FLOPS = 1.0e14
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
    bytes_per_param = {"fp32": 4, "bf16": 2, "int8": 1}[load.precision]
    transfer = offloaded / _HOST_READ_BYTES_PER_S
    reads = max(1, shape.input_tokens / _PROMPT_TOKENS_PER_READ)
    prefill = 2 * load.read_bytes / bytes_per_param * shape.input_tokens / _FLOPS
    passes = math.ceil(shape.input_tokens / MAX_BATCHED_TOKENS)
    step = (load.read_bytes - offloaded) / (HBM_PEAK_GBPS * 1e9 * _HBM_EFFICIENCY)
    return (
        prefill
        + reads * transfer
        + passes * _STEP_OVERHEAD_S
        + (shape.output_tokens - 1) * (step + transfer + _STEP_OVERHEAD_S)
    )


def estimate_cell_s(load, shape) -> float:
    one, p = estimate_request_s(load, shape), load.protocol
    warmup = max(p["warmup_min_requests"] * one, p["warmup_min_seconds"])
    return warmup + max(p["window_min_requests"] * one, p["window_min_seconds"] + one / 2)


def estimate_load_s(load) -> float:
    idle = load.protocol["idle_seconds"] if load.idle_with_engine else 0
    offloaded = min(load.offload_gib * GIB, load.weight_bytes)
    # Weights are pinned in host RAM, and then vLLM warms up with one full prefill that has to read them.
    warm_up = offloaded / _HOST_READ_BYTES_PER_S * MAX_BATCHED_TOKENS / _PROMPT_TOKENS_PER_READ
    return (
        _LOAD_FIXED_S + load.weight_bytes / _LOAD_BYTES_PER_S + offloaded / _PIN_BYTES_PER_S + warm_up + idle
    )
