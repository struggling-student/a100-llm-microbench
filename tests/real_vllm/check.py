"""Runs worker.py against the real vLLM 0.34.0 CPU image. Only the GPU counters are fake. Needs Docker.

    docker run --rm --shm-size 2g -v "$PWD:/repo:ro" --entrypoint python3 vllm/vllm-openai-cpu:v0.34.0-arm64 \
        /repo/tests/real_vllm/check.py tiny
    (or `1b`, which loads the real Llama 3.2 1B in FP32. It needs ./bench download --suite smoke and nearly
    8 GB of memory for Docker.)

Its speeds mean nothing. It proves argument names, streaming, timestamps, exact length and the cache check.
"""

import asyncio
import dataclasses
import gzip
import json
import os
import sys
import tempfile
from pathlib import Path

# OpenCV crashes at import in Docker on an Apple M4 (illegal instruction). vLLM only needs it for video.
STUBS = Path(tempfile.mkdtemp())
(STUBS / "cv2.py").write_text("")
sys.path[:0] = [str(STUBS), "/repo/src"]
os.environ["PYTHONPATH"] = f"{STUBS}:/repo/src"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

TINY = {
    "architectures": ["LlamaForCausalLM"],
    "model_type": "llama",
    "hidden_size": 256,
    "intermediate_size": 512,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "head_dim": 64,
    "vocab_size": 128256,
    "max_position_embeddings": 131072,
    "rms_norm_eps": 1e-05,
    "tie_word_embeddings": True,
    "hidden_act": "silu",
    "torch_dtype": "bfloat16",
    "bos_token_id": 128000,
    "eos_token_id": 128009,
}


def main() -> None:
    from a100_llm_microbench import config, engine, metrics, telemetry, worker
    from a100_llm_microbench.fake_engine import FakeGpu

    os.environ.update(engine.ENVIRONMENT)
    tiny = sys.argv[1] == "tiny"
    out = Path(tempfile.mkdtemp())
    plan = config.build_plan(["smoke"])
    load = next(x for x in plan.loads if x.precision == "fp32")
    shapes = ["128x1", "128x32"]
    path = config.checkpoint_dir(load.checkpoint)
    if tiny:
        path = out / "tiny"
        path.mkdir()
        (path / "config.json").write_text(json.dumps(TINY))
        load = dataclasses.replace(load, kv_bytes_per_token=2 * 2 * 2 * 64 * 4)
        load.kv_cache_memory_bytes = 64 * 2**20
    load.protocol = {
        **load.protocol,
        "warmup_min_seconds": 0.1,
        "window_min_requests": 3,
        "window_min_seconds": 1,
    }

    settings = engine.engine_args(load.to_dict(), str(path), None)
    if tiny:
        settings["load_format"] = "dummy"
    settings["enforce_eager"] = True  # compiled CPU kernels hit the same illegal instruction
    worker.engine_args = lambda *a, **k: settings
    telemetry.Gpu = FakeGpu
    events: list[dict] = []
    job = {"load": load.to_dict(), "shapes": shapes, "prefetch": False, "fake": False, "numa_node": None,
           "instance": "x", "run_dir": str(out), "model_path": str(path), "idle_with_engine": False,
    }  # fmt: skip
    asyncio.run(worker.run(job, events.append))

    assert [e["event"] for e in events] == ["loaded", "start", "done", "start", "done"], events
    for shape in shapes:
        folder = out / "cells" / load.cell_id(shape)
        cell = json.loads((folder / "cell.json").read_text())
        with gzip.open(folder / "requests.jsonl.gz", "rt") as lines:
            requests = [json.loads(x) for x in lines]
        size = config.Shape.parse(shape)
        for r in requests:
            assert sum(r["tokens_per_item"]) == size.output_tokens
            assert r["submit_ns"] < r["token_ns"][0]
            assert r["token_ns"] == sorted(r["token_ns"])
            assert r["cached_tokens"] == 0
            assert r["engine_first_token_s"] and r["engine_last_token_s"]
            delay = r["token_ns"][0] / 1e9 - r["engine_first_token_s"]
            assert 0 <= delay < 0.5, delay
        first = metrics.request_metrics(requests[0], size.input_tokens, size.output_tokens)
        slowest = max(r["token_ns"][-1] - r["submit_ns"] for r in requests) / 1e9
        print(shape, len(requests), "requests", first, f"slowest {slowest:.2f} s")
        outputs = cell["outputs"]
        print("   ", outputs["distinct_outputs"], "distinct output(s)", outputs["first_tokens"][:12])
    info = cell["engine"]
    print(json.dumps(info, indent=1))
    assert info["prefix_caching"] is False and info["max_num_batched_tokens"] == engine.MAX_BATCHED_TOKENS
    assert info["kv_blocks"] * info["kv_block_tokens"] >= load.max_model_len
    if not tiny:
        # The CPU backend repacks linear layers and drops the originals: the embedding and 33 norms remain.
        assert info["weight_bytes"] == (128256 + 33) * 2048 * 4, info["weight_bytes"]
    print("PASS")


if __name__ == "__main__":
    main()
