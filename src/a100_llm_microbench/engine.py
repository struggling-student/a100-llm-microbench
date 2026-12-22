"""The real engine: vLLM 0.34.0 in this process, token IDs in, one request at a time.

This is the only module that imports vllm, and only inside functions, so its settings can be checked anywhere.
"""

from __future__ import annotations

import time
from collections.abc import AsyncIterator
from dataclasses import dataclass

VLLM_VERSION = "0.34.0"
MAX_BATCHED_TOKENS = 8192  # prompts up to this length are prefilled in one pass

# Set for the worker process. NUMA binding only works with the spawn start method.
ENVIRONMENT = {
    "HF_HUB_OFFLINE": "1",
    "VLLM_NO_USAGE_STATS": "1",
    "VLLM_DO_NOT_TRACK": "1",
    "VLLM_WORKER_MULTIPROC_METHOD": "spawn",
}


@dataclass(slots=True)
class Item:
    """One stream item as it arrived. It can carry more than one token."""

    t_ns: int
    token_ids: list[int]
    cached_tokens: int | None = None
    engine_first_ts: float | None = None
    engine_last_ts: float | None = None


def engine_args(load: dict, model_path: str, numa_node: int | None, prefetch: bool = False) -> dict:
    """The complete vLLM settings of one load. `load` is config.Load as a dictionary."""
    args = {
        "model": model_path,
        "dtype": load["dtype"],
        "max_model_len": load["max_model_len"],
        "kv_cache_memory_bytes": load["kv_cache_memory_bytes"],
        "max_num_seqs": 1,
        "max_num_batched_tokens": MAX_BATCHED_TOKENS,
        "enable_prefix_caching": False,
        "distributed_executor_backend": "uni",  # model in the engine's own process, no queue between them
        "enforce_eager": load["enforce_eager"],
        "skip_tokenizer_init": True,
        "disable_log_stats": False,
        "generation_config": "vllm",
        "worker_extension_cls": f"{__name__}.WorkerProbe",
    }
    if numa_node is not None:
        args["numa_bind_nodes"] = [numa_node]
    if prefetch:
        args |= {"offload_backend": "prefetch", **load["prefetch_fallback"]}
    elif load["offload_gib"]:
        args |= {"offload_backend": "uva", "cpu_offload_gb": load["offload_gib"]}
    return args


class WorkerProbe:
    """vLLM adds this class to its GPU worker, so facts are read from the live model, not from logs."""

    def a100_probe(self) -> dict:
        import os

        import torch
        from vllm.model_executor.offloader.base import get_offloader

        offloader = get_offloader()
        backend = {"UVAOffloader": "uva", "PrefetchOffloader": "prefetch"}.get(type(offloader).__name__)
        model = self.model_runner.get_model()
        cuda = torch.cuda.is_available()
        total = in_host = 0
        for _, p in model.named_parameters():  # a tensor shared by two layers is listed once
            size = p.numel() * p.element_size()
            total += size
            if cuda and (p.device.type == "cpu" or getattr(p, "_vllm_is_uva_offloaded", False)):
                in_host += size
        if backend == "prefetch":  # its parameters point at small GPU buffers; the offloader keeps the count
            in_host = offloader.total_offloaded_bytes
        attention, kernels = set(), set()
        for module in model.modules():
            if hasattr(module, "get_attn_backend"):
                attention.add(module.get_attn_backend().get_name())
            kernel = getattr(getattr(module, "scheme", None), "kernel", None)
            if kernel is not None:
                kernels.add(type(kernel).__name__)
        return {
            "pid": os.getpid(),
            "attention_backend": ", ".join(sorted(attention)) or None,
            "quantized_kernel": ", ".join(sorted(kernels)) or None,
            "offload_backend": backend,
            "weight_bytes": total,
            "offloaded_bytes": in_host,
            "uva_bytes_requested": getattr(offloader, "cpu_offload_bytes", None),
            "pinned_host_memory": getattr(offloader, "pin_memory", None),
        }


class VllmEngine:
    def __init__(self, args: dict) -> None:
        self.args = args
        self.engine = None

    async def start(self) -> dict:
        """Load the model. Returns what the engine says it really uses."""
        import vllm
        from vllm.engine.arg_utils import AsyncEngineArgs
        from vllm.v1.engine.async_llm import AsyncLLM

        self.engine = AsyncLLM.from_engine_args(AsyncEngineArgs(**self.args))
        probe = (await self.engine.collective_rpc("a100_probe"))[0]
        config = self.engine.vllm_config
        cache, scheduler = config.cache_config, config.scheduler_config
        model_dtype = str(config.model_config.dtype).removeprefix("torch.")
        info = {
            "vllm": vllm.__version__,
            "executor": str(config.parallel_config.distributed_executor_backend),
            "async_scheduling": scheduler.async_scheduling,
            "chunked_prefill": scheduler.enable_chunked_prefill,
            "max_num_batched_tokens": scheduler.max_num_batched_tokens,
            "max_num_seqs": scheduler.max_num_seqs,
            "max_model_len": config.model_config.max_model_len,
            "model_dtype": model_dtype,
            "kv_dtype": model_dtype if cache.cache_dtype == "auto" else str(cache.cache_dtype),
            "kv_cache_memory_bytes": cache.kv_cache_memory_bytes,
            "kv_blocks": cache.num_gpu_blocks,
            "kv_block_tokens": cache.block_size,
            "prefix_caching": cache.enable_prefix_caching,
            "enforce_eager": config.model_config.enforce_eager,
            "cudagraph_mode": str(config.compilation_config.cudagraph_mode),
            "numa_bind_nodes": config.parallel_config.numa_bind_nodes,
            **probe,
        }
        if info["prefix_caching"]:
            raise RuntimeError("prefix caching is on after loading; it must be off")
        return info

    async def stream(self, request_id: str, ids: list[int], max_tokens: int) -> AsyncIterator[Item]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        params = SamplingParams(
            temperature=0.0,
            max_tokens=max_tokens,
            ignore_eos=True,
            detokenize=False,
            output_kind=RequestOutputKind.DELTA,
        )
        async for out in self.engine.generate(TokensPrompt(prompt_token_ids=ids), params, request_id):
            now = time.monotonic_ns()
            metrics = getattr(out, "metrics", None)
            yield Item(
                t_ns=now,
                token_ids=list(out.outputs[0].token_ids) if out.outputs else [],
                cached_tokens=out.num_cached_tokens,
                engine_first_ts=getattr(metrics, "first_token_ts", None),
                engine_last_ts=getattr(metrics, "last_token_ts", None),
            )

    async def close(self) -> None:
        if self.engine is not None:
            self.engine.shutdown(timeout=30)
            self.engine = None
