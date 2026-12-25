# Rehearsal on a Quadro RTX 6000

This branch runs the benchmark on a 24 GB Turing card of a shared Slurm cluster, to find what breaks before the A100
run. Its numbers are not results: the windows are short and other users share the node.

## Run it

From the repository in the home directory of the cluster. Always name the same node: everything is installed on its
local disk.

```bash
sbatch -w node126 scripts/slurm.sh "download --suite smoke" smoke
```

```bash
sbatch -w node126 scripts/slurm.sh "download --suite memory,control" "run --suite memory,control"
```

A job ends after 30 minutes and the benchmark stops cleanly. Continue with:

```bash
sbatch -w node126 scripts/slurm.sh "run --resume"
```

The 70B needs 75 GB of free disk on the node and more memory:

```bash
sbatch -w node113 --mem=110G scripts/slurm.sh "download --suite overflow" "run --suite overflow"
```

## What differs from `main`

| Here | Why |
| --- | --- |
| FP16 instead of BF16 | Turing has no BF16 |
| 8B FP32, and 8B FP16 with 32,768 tokens, are skipped | They do not fit in 24 GB |
| 70B with 52 GiB in host RAM (40 on `main`), 8 output tokens (64 on `main`) | Smaller GPU, slower link |
| Shorter windows and fewer requests | 30-minute jobs |
| No server power | No root and no `ipmitool` |
| The GPU is the one Slurm assigned (`CUDA_VISIBLE_DEVICES`) | Other jobs use the other GPU |
| Binds to a NUMA node where the job has CPUs, or not at all if too little is free | Slurm assigns CPUs; the nodes have 32 GB |

## What it showed (24 December 2026)

Real vLLM 0.34.0 on a real GPU. All 83 cells finished: 8 smoke, 63 memory, 8 control, 4 overflow. Numbers refer to the table in [first-run.md](first-run.md).

| # | Question | Answer here |
| --- | --- | --- |
| 1 | INT8 with weights in host RAM | Works with the default UVA method for 1B, 8B and 70B. Same first tokens as without offload (1B, 8B). |
| 2 | Driver and CUDA 13 | Works with drivers 595 and 610. |
| 3 | PCIe counters | The byte counter is 32-bit on this card and is refused. The sampled fallback works. |
| 5 | Memory on one NUMA node | Binding works: all of the engine's private memory was on the chosen node. |
| 6 | FP32 finds an attention kernel | Yes, Triton. |
| 7 | 70B with weights in pinned host RAM | Works, 52 GiB, without NUMA binding. |

Also confirmed: downloads and their SHA-256, stopping on SIGTERM, `--resume` (earlier cells are not touched), GPU
energy, and the tables, which were recomputed from the raw files.

## What it could not show

- **Server power** (`ipmitool`, `sudo`, `node.csv`): not tested at all. Number 4 stays open.
- **FlashAttention and BF16.** Every model used the Triton kernel here; the A100 uses FlashAttention for 16-bit types.
- **8B FP32**, and the 40 GB memory limits (number 8).
- **The 64-bit PCIe byte counter**, PCIe gen 4 (number 9), and the prefetch fallback, which was never needed.

## Found here, also true on `main`

1. **The time left was wrong after `--resume`.** It counted finished cells as work done in no time. Fixed on this branch.
2. **A healthy 70B cell could be stopped as hanging.** The limit was 60 minutes without a message, and a cell sends none
   while it runs. At the speed seen here, the longest 70B cell on the A100 would take 62 minutes. Now 3 hours here.
3. **The estimate for `overflow` is too low.** The plan assumes that weights in host RAM are read at the full PCIe
   speed. Here decoding reached 3.4 to 4 GB/s of a possible 12.
4. **The 70B loads for a long time without a message**: 17 minutes here, of which 12 are vLLM's own warm-up. The
   estimate says 2. It is not a hang.
5. **On a shared or Slurm machine `main` takes the first 40 GB A100**, not the one assigned to the job.
6. **Read the time to first token from the `x1` cells.** vLLM starts the next step before it hands over a token. In
   eager mode with a short prompt that delays the first one: 8B INT8, 47 ms for 128x1 and 93 ms for 128x64.
