"""With the real CUDA build of vLLM installed (no GPU needed): are all our settings accepted, and which CUDA?

.venv/bin/python tests/real_vllm/args.py
"""

import importlib.metadata
import subprocess
from pathlib import Path

import vllm
from vllm.engine.arg_utils import AsyncEngineArgs

from a100_llm_microbench import config, engine

assert importlib.metadata.version("vllm") == vllm.__version__ == engine.VLLM_VERSION
count = 0
for load in config.build_plan(["smoke", "memory", "control", "overflow"]).loads:
    for prefetch in {False, bool(load.prefetch_fallback)}:
        AsyncEngineArgs(**engine.engine_args(load.to_dict(), "model", 0, prefetch))
        count += 1
library = next(Path(vllm.__file__).parent.glob("_C*.so"))
needed = subprocess.run(["readelf", "-d", str(library)], capture_output=True, text=True, check=True).stdout
assert "libcudart.so.13" in needed, needed
print(f"vLLM {vllm.__version__}: {count} sets of arguments accepted; its kernels are linked to CUDA 13")
