![a100-llm-microbench](assets/banner.svg)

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
- 130 GB of free disk, and about 66 GB of free RAM on the CPU socket next to the GPU

No Hugging Face account is needed. The driver, clocks and power limits are never changed.

## Run it

Times marked *est.* are estimates; nobody has measured them yet.

**1. Get the code**, on the disk that has the free space.

```bash
git clone https://github.com/struggling-student/a100-llm-microbench.git
cd a100-llm-microbench
```

**2. Install** (*est.* 10 minutes). It ends with a check of the server. Success is the word `Ready.`
Every line marked `FAIL` shows the command that fixes it; then run `./bench doctor` to check again.

```bash
./setup.sh
```

**3. Try it on the small model** (4.5 GB download, then *est.* 10 minutes). Success is `Everything works.`

```bash
./bench download --suite smoke
./bench smoke
```

If one of its lines says `FAIL`, stop here and send the result back with `./bench pack`.

**4. Download the other models** (98 GB more). If it stops, run it again: it continues.

```bash
./bench download
```

**5. Run everything** (*est.* 2 hours) inside `tmux`, so it goes on if your connection drops.

```bash
tmux new -s bench
./bench run
```

Type your `sudo` password when asked, once, at the start. Then leave with `Ctrl-b` followed by `d`, and come
back with `tmux attach -t bench`. Do not use the server for anything else meanwhile. Each finished measurement
prints one line. A model that fails is recorded and the run goes on. Success is a last line that says
`Next: ./bench pack`.

**6. Send the results.** This writes one `.tar.gz` file and prints its name.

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
| Driver too old | `sudo apt install nvidia-driver-580-server`, then reboot |
| GPU in use | `nvidia-smi` shows the process; stop it |
| Server power not readable | `sudo modprobe -a ipmi_si ipmi_devintf`, or measure without it: `./bench run --no-server-power` |
| Out of memory | nothing, the run continues; the report lists what was not measured |
| Run interrupted | `./bench run --resume` keeps finished measurements and does the rest |
| Not enough disk | clone the repository again on a larger disk; the models are stored inside it |

## More

- [docs/first-run.md](docs/first-run.md): what could not be tested without a GPU, and how to check it
- [docs/metrics.md](docs/metrics.md): how each number is defined, and its limits
- [docs/decisions.md](docs/decisions.md): what was chosen and why

The code is under the [MIT license](LICENSE). The models are under the
[Llama 3.1](https://www.llama.com/llama3_1/license/) and [Llama 3.2](https://www.llama.com/llama3_2/license/)
community licenses.
