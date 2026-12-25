![a100-llm-microbench](assets/banner.svg)

> **This branch (`quadro-rtx-6000`) is a rehearsal.** It runs the benchmark on a Quadro RTX 6000 24 GB of the Sapienza
> Slurm cluster, to find what breaks before the A100 run. Its numbers are not results. The A100 version is on `main`;
> the rest of this README describes that one. See [docs/quadro-rtx-6000.md](docs/quadro-rtx-6000.md).

Measures the speed, memory traffic and energy of Llama models on one NVIDIA A100 40 GB with vLLM, one request at a time.

![Python 3.12](https://img.shields.io/badge/Python-3.12-14202b?style=flat)
![vLLM 0.34.0](https://img.shields.io/badge/vLLM-0.34.0-14202b?style=flat)
![CUDA 13](https://img.shields.io/badge/CUDA-13-14202b?style=flat)
![uv](https://img.shields.io/badge/installed_with-uv-14202b?style=flat)
![Ubuntu 22.04](https://img.shields.io/badge/Ubuntu-22.04-14202b?style=flat)
![License: MIT](https://img.shields.io/badge/License-MIT-14202b?style=flat)

## What it measures

| | |
| --- | --- |
| Speed | time to first token, prompt and output tokens per second, time between tokens |
| Energy | joules per token and per request, for the GPU and for the whole server (through `ipmitool`) |
| Memory | PCIe traffic when weights stay in host RAM (measured); GPU memory bandwidth (estimated from sizes) |
| Models | Llama 3.2 1B, 3.1 8B (FP32, BF16, INT8) and 3.1 70B (INT8, larger than the GPU's memory) |

The prompts are the same token IDs as in the companion
[CPU benchmark](https://github.com/struggling-student/benchmark), so the results can be compared.

## Requirements

- NVIDIA A100 40 GB with nothing else running on it, and **driver 580 or newer** (check with `nvidia-smi`)
- Ubuntu 22.04 on x86_64, with `sudo` (to install packages and to read the server's power)
- 130 GB of free disk where you clone this, and 9 GB in your home directory
- about 66 GB of free RAM on the CPU socket next to the GPU (`./bench doctor` checks this)

No Hugging Face account is needed. The driver, clocks and power limits are never changed.

## Run it

Times marked *est.* are estimates; nobody has measured them yet.

**1. Get the code.**

```bash
git clone https://github.com/struggling-student/a100-llm-microbench.git
cd a100-llm-microbench
```

**2. Install** (*est.* 10 minutes). It ends with a check of the server. Success is the word `Ready.`
Every line marked `FAIL` shows the command that fixes it. Then run `./bench doctor` to check again. If only the
server's power cannot be read, you can go on without it: see [If something fails](#if-something-fails).

```bash
./setup.sh
```

**3. Try it on the small model** (4.5 GB download, then *est.* 10 minutes). Success is `Everything works.`
If a line says `FAIL`, stop here and send the file that `./bench pack` makes.

```bash
./bench download --suite smoke && ./bench smoke
```

**4. Open a `tmux` window**, so the next steps go on if your connection drops. The same command brings you back to it
later. To leave it without stopping anything, press `Ctrl-b`, then `d`.

```bash
tmux new -A -s bench
```

**5. In that window, download the other models** (98 GB: about 35 minutes at 50 MB/s). Success is a last line that
says `All checkpoints are in models/`. If it stops, run it again: finished files are kept.

```bash
./bench download
```

**6. In the same window, run everything** (*est.* 2 hours). Type your `sudo` password when asked, once, at the start.
Do not use the server for anything else meanwhile. Each finished measurement prints one line; a model that fails is
recorded and the run goes on. Success is a last line that starts with `Next: ./bench pack`.

```bash
./bench run
```

**7. Pack the results** and send the file it names to the person who asked you to run this.

```bash
./bench pack
```

## Results

Each run has its own directory in `results/`. The three files to open:

- `report.md`: the tables, the state of the machine, and every warning
- `summary.csv`: one line per measurement, all metrics; an empty value has its reason in `null_reasons`
- `environment.json`: hardware, driver, versions and checkpoints

The raw data (every token's time, every power sample) is next to them. `./bench report` rebuilds the tables from it.

## If something fails

| What you see | What to do |
| --- | --- |
| Driver too old, or it does not answer | `sudo apt install nvidia-driver-580-server`, then reboot |
| GPU in use | `nvidia-smi` shows the process; stop it |
| Server power not readable | `sudo modprobe -a ipmi_si ipmi_devintf`; or add `--no-server-power` to `smoke` and `run` |
| Out of memory | nothing, the run continues; the report lists what was not measured |
| Run interrupted | go back into `tmux`, then `./bench run --resume`: finished measurements are kept |
| Not enough disk | clone the repository again on a larger disk; the models are stored inside it |

## More

- [docs/first-run.md](docs/first-run.md): what could not be tested without a GPU, and how to check it
- [docs/metrics.md](docs/metrics.md): how each number is defined, and its limits
- [docs/decisions.md](docs/decisions.md): what was chosen and why

The code is under the [MIT license](LICENSE). The models are under the
[Llama 3.1](https://www.llama.com/llama3_1/license/) and [Llama 3.2](https://www.llama.com/llama3_2/license/)
community licenses.
