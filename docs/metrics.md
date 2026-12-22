# Metrics

One request at a time, greedy decoding, exact output length, prefix cache off. A cell is one model, one precision
and one shape, written `PxN`: P prompt tokens, N output tokens. Names are the columns of `summary.csv`.

Each cell warms up (at least 1 request and 3 s), then repeats the same request for at least 30 s and 6 requests
(3 for the 70B). **Speed and energy come from the same requests in the same window.** In the window, the measuring
process writes nothing to disk and has Python's garbage collector off; vLLM's own process and the power samplers work
as usual. `busy_fraction` is the share of the window spent inside requests.

## Speed

Times come from one monotonic clock, read when each token reaches the client. For speed metrics, the plain column is
the median over requests; `_min`, `_max` and `_cv` (standard deviation / mean) follow.

| Column | Definition |
| --- | --- |
| `ttft_s` | first token time - submit time |
| `prefill_tps` | P / `ttft_s` |
| `decode_tps` | (N - 1) / (last token time - first token time) |
| `itl_p50_s`, `itl_p99_s` | median and 99th percentile of the gaps between tokens of one request |
| `e2e_s` | last token time - submit time |

vLLM can deliver two tokens in one item. Then the gaps are not known, so `itl_*` is empty and
`merged_requests` counts it. `ttft_s` and `decode_tps` stay valid, unless the first item itself was merged.
`cv_flag` is true when `ttft_s` or `decode_tps` varies by more than 5%.

## Energy

- **GPU**: the difference of the GPU's own energy counter (NVML) at the two ends of the window.
- **Server**: `ipmitool dcmi power reading`, about twice per second, integrated with trapezoids and interpolated at
  the two ends of the window. It is never extrapolated: a gap over 2 s gives an empty value with the reason.

| Column (each for `gpu_` and `server_`) | Definition |
| --- | --- |
| `avg_power_w` | energy of the window / its length |
| `energy_per_request_j` | energy of the window / number of requests |
| `j_per_prompt_token` | on a `Px1` cell: energy per request / P |
| `j_per_output_token` | (energy per request of `PxN` - of `Px1`) / (N - 1), same P, same model load |
| `..._net` | the same after subtracting idle power x time |

`host_power_w` is server power minus GPU power: CPUs, RAM, fans and power supply losses. Idle power is measured for
60 s before the first model loads, after 30 s of rest. A second idle period, with the 8B in BF16 loaded, is only
reported. In a server with several GPUs, server and host power include all of them.

Limits:

- On the A100 the NVML power sensor looks at only about 25% of the time
  ([arXiv 2312.02741](https://arxiv.org/abs/2312.02741)). Long windows of repeated requests average this out; a
  single request would not.
- A server's power reading can refresh more slowly than it is read. `./bench doctor` and the report say how often it
  really changed. Windows of 30 s are long compared with a refresh of 1 or 2 s, but not with one of 10 s.
- These cases add a line to `warnings`: a reading that does not move when a cell begins or refreshes slower than every
  5 s, server power below GPU power, an idle period that was not steady (after a second try), a negative net energy,
  a clock that went back.
- Two cases cannot be seen: a server that reports a moving average, and a constant extra load during the idle period.
  [first-run.md](first-run.md) says how to check the first.

## Memory traffic

| Column | Definition |
| --- | --- |
| `hbm_read_gbps_nominal` | (weights read per token on the GPU + KV cache read) x `decode_tps`. **Not measured.** |
| `hbm_fraction_of_peak_nominal` | the same / 1555 GB/s, the data sheet peak |
| `pcie_bytes_per_step_nominal` | bytes of weights in host RAM: each crosses PCIe once per output token. **Not measured.** |
| `pcie_gbps_measured` | bytes received by the GPU / window length |
| `pcie_bytes_per_step_measured` | bytes received by the GPU / number of passes, prompt included |
| `pcie_bytes_per_output_token_measured` | (bytes per request of `PxN` - of `Px1`) / (N - 1) |
| `pcie_source` | `byte counter`, or `sampled throughput` if the counter is missing or well below the samples |

"KV cache read" uses the average length during decoding, P + N/2. A step is one forward pass: one per 8,192 prompt
tokens, then one per output token after the first.

Compare the nominal PCIe value with `pcie_bytes_per_output_token_measured`; a ratio below 0.8 or above 1.6 adds a
warning (the counter may include packet headers, so somewhat above 1 is normal). Do not compare it with the prompt: with the UVA method the GPU reads host RAM directly, and a long prompt may
read the same weights several times. With the `prefetch` method, weights are first copied to GPU memory, so they count
as GPU memory reads too.

In column names, `gbps` means gigabytes (10^9 bytes) per second.

## Other columns

| Column | Meaning |
| --- | --- |
| `status` | `ok`, `failed`, or `missing` (not run yet); the reason is in `warnings` |
| `offload_gib`, `offload_backend` | GiB of weights asked to stay in host RAM, and vLLM's method (`uva` or `prefetch`) |
| `requests`, `window_s` | requests in the window, and its length in seconds |
| `weights_on_gpu_bytes`, `weights_in_host_bytes` | where the weights are, read from the loaded model |
| `kv_cache_bytes` | KV cache reserved on the GPU, a little more than the longest request needs |
| `gpu_memory_peak_bytes` | highest GPU memory in use, sampled about ten times per second |
| `sm_mhz_mean`, `temp_c_max` | mean GPU clock and highest GPU temperature in the window |
| `pcie_gen`, `pcie_width` | highest PCIe generation and lanes seen in the window; both drop when the GPU is idle |
| `throttle` | what limited the clocks: `power cap` is common under load, `thermal` is a cooling problem |

## Reading the comparisons

- **FP32 and BF16 do not use the same attention kernel.** FlashAttention only supports 16-bit types. Part of the
  difference is the kernel, not the number of bytes. `attention_backend` names the kernel.
- **`control` and `overflow` run in eager mode** (no CUDA graphs) and `memory` does not. Compare them with each
  other only.
- **INT8 is W8A8**: one scale per output channel, activations quantized per token, embedding and LM head in BF16.
  TinyLlama.c uses Q8_0, one scale per 32 weights. Both are 8-bit; the arithmetic is not the same.
