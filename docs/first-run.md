# First run: what to check

Built without a GPU. The installation, the commands, the failures and `--resume` were tested on Ubuntu 22.04 with a
fake engine. The real vLLM 0.34.0 accepted every setting, and measured the real 1B in FP32 on a CPU. The points below could only be tested on the real server.

In December 2026 the branch `quadro-rtx-6000` ran every suite on a 24 GB Quadro RTX 6000. Weights in host RAM (point 1,
and the 70B of point 7), `--resume` and the archive worked there. That card has no BF16, no FlashAttention and no 64-bit
PCIe counter, and its server's power could not be read, so all points stay open for the A100.

Points 1 to 6 are answered by `./setup.sh` and `./bench smoke`, before the long run.

| # | Not yet verified | Command | Good result | If not |
| --- | --- | --- | --- | --- |
| 1 | INT8 with weights in host RAM works on a GPU | `./bench smoke` | `ok INT8 with weights in host RAM, same output` and `ok PCIe traffic matches ...` | Send `./bench pack`. The 70B has a second method; the 8B control does not. |
| 2 | Driver and CUDA 13 | `./bench doctor` | `ok driver`, 580 or newer | Install the driver it names. |
| 3 | PCIe traffic counters | `./bench smoke`, then column `pcie_source` | `byte counter` | `sampled throughput` is usable but less exact. |
| 4 | How often the server's power reading changes | `./bench doctor` | `power refresh`: 2 s or less | Slower than 5 s: treat server energy per cell with care. |
| 5 | Memory stays on the GPU's own CPU socket | `./bench smoke` | `ok memory on node ...` | `no binding` is normal on a server with one node. |
| 6 | FP32 finds a working attention kernel | `./bench smoke` | FP32 cells finished; `attention_backend` is not empty | Only FP32 is lost; the rest is valid. |
| 7 | 70B: 40 GiB of pinned RAM on one node | `./bench run --suite overflow` | 4 cells, `offload_backend` is `uva` | `prefetch` is valid too; the label says so. |
| 8 | 8B FP32 fits with 8,192-token prompts | `./bench run --suite memory` | no `out of memory` in the report | Those cells are listed as not measured. |
| 9 | Real PCIe speed under load | column `pcie_gen`, `pcie_width` of `control` | 4 and 16 | Lower values are real; they explain a slow 70B. |
| 10 | The GPU is not slowed by heat or power | column `throttle` | empty, or `power cap` | `thermal`: check the cooling and repeat. |

Also unverified: every time in the README and in `./bench plan`. They are arithmetic, not measurements on an A100. For
weights in host RAM the arithmetic uses the speed seen on the Quadro, doubled for PCIe gen 4.

Three quick checks of plausibility on the finished run:

- **Always do this one.** When a model starts working, `power_w` in `node.csv` should rise within 1 or 2 s of `power_w` in `gpu.csv`. If it
  climbs slowly for 10 s or more, the server reports an average: energy of short cells is then smoothed.
- `gpu_avg_power_w` stays below the card's limit (250 W on the PCIe card), and server power is higher than GPU power.
- In `control`, `pcie_bytes_per_output_token_measured` is close to `pcie_bytes_per_step_nominal` with offload, and near
  zero without. `pcie_bytes_per_step_measured` may be much higher for long prompts; that is not a fault.
