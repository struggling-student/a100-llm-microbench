# Decisions

| Choice | Why |
| --- | --- |
| uv and a lock file, no container or VM | The server needs only a driver. A VM would hide NUMA, PCIe and the BMC. |
| vLLM 0.34.0, Python 3.12 | Same vLLM as the CPU benchmark. Its wheel is a CUDA 13 build, hence driver 580. |
| `AsyncLLM` in the measuring process, token IDs in | No HTTP server or tokenizer in the timings. |
| One request in flight, greedy, prefix cache off | Matches the CPU benchmark. Checked after loading, and per request. |
| KV cache size set explicitly | vLLM would otherwise fill the GPU, and the memory column would say nothing. |
| 70B INT8 with 40 GiB in host RAM | The case larger than 40 GB. Uses only the RAM next to the GPU. |
| 8B INT8 with and without 5 GiB in host RAM | Shows the PCIe cost alone, on a model that fits. |
| One process per model load | A crash loses one cell, and the GPU's memory is really free before the next load. |
| Metrics computed only from saved raw data | Every number can be recomputed with `./bench report`. |

## Found while building

- **Checkpoints from mirrors.** The official Llama repositories need an account. The pinned mirrors of the 1B and 8B
  were compared, file by file, with copies of the official weights: the SHA-256 are identical. INT8 checkpoints are
  the public ones from Red Hat AI. Every file is checked after download.
- **70B bytes per step** are 70.57 GB, from the headers of the pinned files.
- **`max_num_batched_tokens` is 8192.** The CPU benchmark used the engine's default. Prompts up to 8,192 tokens are
  processed in one pass here; 32,768 tokens take four.
- **KV cache headroom.** vLLM counts in blocks and keeps one for itself, so 10% extra is too little for short
  contexts. At least 256 extra tokens are added.
- **Two offload methods.** vLLM's default (UVA) moves INT8 weights after pinning them, a path we could not test. If no
  70B cell finishes, the load is tried once more with vLLM's `prefetch` method. `offload_backend` names the one used.
- **Offload must not change results.** Cells with and without offload must start with the same 8 tokens, or the
  report warns.
- **PCIe byte counter.** We could not confirm that the A100 supports it. It is used only if it is a 64-bit value
  and is not well below the sampled throughput; otherwise the samples are used.
- **NUMA.** The engine starts under `numactl` and vLLM binds itself too. Memory pinned by the driver is not listed per
  process, so the growth of the node's used memory is checked as well.
- **Traffic proves the offload.** vLLM marks a weight as offloaded; that alone does not prove where it is. The smoke
  test fails if the PCIe bytes per output token do not match the size of the offloaded weights.
- **In-process executor.** With one GPU vLLM runs the model inside its engine process. This is now asked for by name:
  the CPU build uses a separate process, and its queue once held a token back for 60 s in our tests.
- **Resumed runs.** If `Px1` and `PxN` come from different engine processes, the energy per output token is still
  computed, with a warning.
- **Net energy** subtracts the idle power measured without an engine: it is what the server costs when it waits.
- **The sampler ignores empty and zero readings** and gives `ipmitool` 5 s to answer. The reading command itself is
  unchanged.
