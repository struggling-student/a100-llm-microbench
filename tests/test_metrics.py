"""summary.csv from a small run written by hand, so every expected number can be checked on paper."""

import csv
import gzip
import json

import pytest

from a100_llm_microbench import config, metrics, report
from a100_llm_microbench.telemetry import GPU_COLUMNS

LOAD = "smoke__llama-3.2-1b__bf16"


def request(submit_s, ttft_s, gap_s, tokens, per_item=1):
    """Tokens at a steady pace, in seconds from the start of the window."""
    stamps = [submit_s + ttft_s + gap_s * i for i in range(1 + (tokens - 1) // per_item)]
    return {
        "submit_ns": round(submit_s * 1e9),
        "token_ns": [round(t * 1e9) for t in stamps],
        "tokens_per_item": [1] + [per_item] * (len(stamps) - 1),
        "cached_tokens": 0,
        "token_ids": list(range(tokens)),
    }


def write_cell(run, load, shape, start, requests, *, instance="a", gpu_watts=200, **changes):
    size = config.Shape.parse(shape)
    seconds = 10.0
    name = load.cell_id(shape)
    folder = run / "cells" / name
    folder.mkdir(parents=True)
    with gzip.open(folder / "requests.jsonl.gz", "wt") as out:
        out.writelines(json.dumps(r) + "\n" for r in requests)
    cell = {
        "cell": name, "status": "ok", "fake": True, "suite": load.suite, "model": load.model,
        "precision": load.precision, "input_tokens": size.input_tokens, "output_tokens": size.output_tokens,
        "offload_gib": load.offload_gib, "load": load.id, "load_instance": instance,
        "window": {"warmup_epoch": start - 4,
                   "start_epoch": start, "end_epoch": start + seconds, "seconds": seconds,
                   "requests": len(requests), "gpu_energy_mj": [0, gpu_watts * seconds * 1000],
                   "pcie_tx_bytes": [0, 0], "pcie_rx_bytes": [0, 100e9]},
        "outputs": {"distinct_outputs": 1, "distinct_tokens": 20, "first_tokens": [1, 2, 3]},
        "kv_bytes_per_token": load.kv_bytes_per_token, "read_bytes": load.read_bytes,
        "expected_weight_bytes": load.weight_bytes,
        "engine": {"offload_backend": None, "attention_backend": "FLASH_ATTN", "enforce_eager": False,
                   "offloaded_bytes": 0, "weight_bytes": load.weight_bytes, "kv_blocks": 10,
                   "kv_block_tokens": 64, "max_num_batched_tokens": 8192},
        "load_warnings": [], "unsupported_counters": {},
    }  # fmt: skip
    cell.update(changes)
    config.write_json(folder / "cell.json", cell)


@pytest.fixture
def run(tmp_path):
    """Server at 500 W, 400 W idle; GPU at 200 W, 50 W idle. Px1 cell at t=1000, PxN at t=1100."""
    plan = config.build_plan(["smoke"])
    plan.loads = [load for load in plan.loads if load.id == LOAD]
    load = plan.loads[0]
    config.write_json(tmp_path / "plan.json", {**plan.to_dict(), "fake": True})
    env = {
        "fake": True, "idle": {"empty": {"start_epoch": 900, "end_epoch": 960, "gpu_energy_mj": [0, 3e6]}},
        "gpu": {"name": "x", "driver": "x", "power_limit_w": 250, "pcie_gen_max_system": 4,
                "pcie_width_max": 16},
        "cpu": {}, "numa": {"node": None, "reason": "test"}, "os": "x", "kernel": "x",
        "versions": {"vllm": "x", "torch": "x"}, "git_commit": None, "git_modified": False, "events": [],
    }  # fmt: skip
    config.write_json(tmp_path / "environment.json", env)
    rows = [f"{t},{400 if t < 990 else 500}" for t in range(890, 1200)]
    (tmp_path / "node.csv").write_text("\n".join(["epoch,power_w", *rows]) + "\n")
    # One request per second: the first token after 0.1 s, then 31 tokens 0.02 s apart.
    write_cell(tmp_path, load, "128x1", 1000, [request(i, 0.1, 0, 1) for i in range(10)])
    write_cell(tmp_path, load, "128x32", 1100, [request(2 * i, 0.1, 0.02, 32) for i in range(5)])
    return tmp_path


def rows_of(run):
    rows, idle = metrics.compute(run)
    return {r["cell"].rsplit("__", 1)[1]: r for r in rows}, idle


def edit(path, change):
    data = json.loads(path.read_text())
    change(data)
    path.write_text(json.dumps(data))


def test_latency(run):
    rows, _ = rows_of(run)
    r = rows["128x32"]
    assert r["ttft_s"] == pytest.approx(0.1)
    assert r["prefill_tps"] == pytest.approx(1280)
    assert r["decode_tps"] == pytest.approx(50)
    assert r["itl_p50_s"] == r["itl_p99_s"] == pytest.approx(0.02)
    assert r["e2e_s"] == pytest.approx(0.1 + 31 * 0.02)
    assert r["busy_fraction"] == pytest.approx(5 * 0.72 / 10)
    assert "fill only 36%" in r["warnings"]
    assert rows["128x1"]["decode_tps"] is None
    assert "one output token" in rows["128x1"]["null_reasons"]


def test_energy(run):
    rows, idle = rows_of(run)
    one, many = rows["128x1"], rows["128x32"]
    assert idle["empty"]["server"] == pytest.approx(400)
    assert idle["empty"]["gpu"] == pytest.approx(50)
    assert one["server_avg_power_w"] == pytest.approx(500)
    assert one["host_power_w"] == pytest.approx(300)
    assert one["server_energy_per_request_j"] == pytest.approx(500)  # 5000 J, 10 requests
    assert one["server_energy_per_request_net_j"] == pytest.approx(100)  # minus 400 W for 1 s
    assert one["gpu_j_per_prompt_token"] == pytest.approx(200 / 128)
    assert many["server_energy_per_request_j"] == pytest.approx(1000)  # 5000 J, 5 requests
    assert many["server_j_per_output_token"] == pytest.approx((1000 - 500) / 31)
    assert many["server_j_per_output_token_net"] == pytest.approx((200 - 100) / 31)
    assert many["gpu_j_per_output_token"] == pytest.approx((400 - 200) / 31)
    assert many["gpu_j_per_output_token_net"] == pytest.approx((300 - 150) / 31)


def test_nominal_bandwidth(run):
    r = rows_of(run)[0]["128x32"]
    load = config.Plan.from_dict(json.loads((run / "plan.json").read_text())).loads[0]
    expected = (load.read_bytes + load.kv_bytes_per_token * (128 + 16)) * 50 / 1e9
    assert r["hbm_read_gbps_nominal"] == pytest.approx(expected)
    assert r["hbm_fraction_of_peak_nominal"] == pytest.approx(expected / 1555)
    assert r["pcie_gbps_measured"] == pytest.approx(10)
    assert r["pcie_source"] == "byte counter"
    assert r["pcie_bytes_per_step_measured"] == pytest.approx(100e9 / (5 * 32))


def test_missing_single_token_cell_gives_null_not_a_guess(run):
    config.write_json(run / "cells" / f"{LOAD}__128x1" / "cell.json", {"status": "failed", "error": "boom"})
    rows, _ = rows_of(run)
    assert rows["128x1"]["status"] == "failed"
    assert rows["128x32"]["gpu_j_per_output_token"] is None
    assert "no usable Px1 cell" in rows["128x32"]["null_reasons"]


def test_single_token_cell_from_another_process_is_flagged(run):
    edit(run / "cells" / f"{LOAD}__128x1" / "cell.json", lambda c: c.update(load_instance="b"))
    row = rows_of(run)[0]["128x32"]
    assert row["gpu_j_per_output_token"] is not None
    assert "another engine process" in row["warnings"]


def test_unsupported_counters_are_null_never_zero(run):
    def change(cell):
        cell["window"].update(gpu_energy_mj=[None, None], pcie_rx_bytes=[None, None])
        cell["unsupported_counters"] = {"energy counter": "Not Supported"}

    edit(run / "cells" / f"{LOAD}__128x32" / "cell.json", change)
    r = rows_of(run)[0]["128x32"]
    for name in ("gpu_avg_power_w", "gpu_j_per_output_token", "host_power_w", "pcie_gbps_measured"):
        assert r[name] is None
        assert name in r["null_reasons"]
    assert r["server_avg_power_w"] == pytest.approx(500)
    assert "energy counter not supported" in r["warnings"]


def test_power_gap_gives_null_with_the_reason(run):
    kept = [x for x in (run / "node.csv").read_text().splitlines() if not x.startswith(("1104", "1105"))]
    (run / "node.csv").write_text("\n".join(kept) + "\n")
    rows, _ = rows_of(run)
    assert rows["128x32"]["server_avg_power_w"] is None
    assert "gap of 3.0 s" in rows["128x32"]["null_reasons"]
    assert rows["128x1"]["server_avg_power_w"] == pytest.approx(500)


def test_merged_items_drop_only_the_gaps_between_tokens(run):
    path = run / "cells" / f"{LOAD}__128x32" / "requests.jsonl.gz"
    with gzip.open(path, "wt") as out:
        out.writelines(json.dumps(request(2 * i, 0.1, 0.04, 33, per_item=2)) + "\n" for i in range(5))
    edit(path.with_name("cell.json"), lambda c: c.update(output_tokens=33))
    r = metrics.cell_row(
        json.loads(path.with_name("cell.json").read_text()),
        [json.loads(x) for x in gzip.decompress(path.read_bytes()).splitlines()],
        {"seconds": 10.0, "gpu": 2000, "server": 5000, "gpu_reason": None, "server_reason": None},
        metrics.Series(run / "gpu.csv"),
    )
    assert r["merged_requests"] == 5
    assert r["itl_p50_s"] is None
    assert r["ttft_s"] == pytest.approx(0.1)
    assert r["decode_tps"] == pytest.approx(50)


def test_pcie_falls_back_when_the_counter_contradicts_the_samples(run):
    lines = [",".join(GPU_COLUMNS)]
    for i in range(20):
        sample = dict.fromkeys(GPU_COLUMNS, "")
        sample.update(epoch=1100 + i / 2, pcie_rx_kbps=20_000_000, throttle_reasons=4, power_w=200)
        lines.append(",".join(str(v) for v in sample.values()))
    (run / "gpu.csv").write_text("\n".join(lines) + "\n")
    r = rows_of(run)[0]["128x32"]
    assert r["pcie_gbps_measured"] == pytest.approx(20)
    assert r["pcie_source"] == "sampled throughput"
    assert "below the samples" in r["warnings"]
    assert r["throttle"] == "power cap"


def rewrite_power(run, watts):
    rows = [f"{t / 2},{watts(t / 2)}" for t in range(1780, 2400)]
    (run / "node.csv").write_text("\n".join(["epoch,power_w", *rows]) + "\n")


def test_a_stuck_server_reading_is_flagged(run):
    rewrite_power(run, lambda t: 150 if t > 1090 else 500 + int(2 * t) % 3)
    rows, _ = rows_of(run)
    assert rows["128x32"]["host_power_w"] == pytest.approx(-50)
    assert "below the GPU's" in rows["128x32"]["warnings"]
    assert "did not move when this cell began" in rows["128x32"]["warnings"]
    assert "did not move" not in rows["128x1"]["warnings"]


def test_a_steady_reading_inside_the_window_is_normal(run):
    rewrite_power(run, lambda t: 400 if t < 1098 else 500)
    r = rows_of(run)[0]["128x32"]
    assert "did not move" not in r["warnings"] and "changes less than" not in r["warnings"]


def test_the_report_judges_the_reading_from_the_samples(run):
    rewrite_power(run, lambda t: 500 + int(2 * t) % 3)  # environment.json has no refresh time in this run
    report.rebuild(run)
    text = (run / "report.md").read_text()
    assert "never changed" not in text and "refreshes about every 0.50 s" in text


def test_an_idle_baseline_that_drifts_is_flagged(run):
    rewrite_power(run, lambda t: 750 - 4 * (t - 900) if t < 960 else 500)
    r = rows_of(run)[0]["128x1"]
    assert "idle power was not steady" in r["warnings"]
    assert r["server_energy_per_request_net_j"] < 0
    assert "server net energy is negative" in r["warnings"]


def offload(cell, backend, received):
    cell.update(offload_gib=1)
    cell["engine"].update(offload_backend=backend, offloaded_bytes=1_000_000_000)
    cell["window"]["pcie_rx_bytes"] = [0, received]


@pytest.mark.parametrize(("per_token", "good"), [(1.0e9, True), (1.31e9, True), (0.0, False), (5e9, False)])
def test_offloaded_weights_must_show_up_as_pcie_traffic(run, per_token, good):
    # A long prompt may read the same weights many times: that is in both cells and cancels out.
    prefill = 16e9
    for shape, requests, steps in (("128x1", 10, 0), ("128x32", 5, 31)):
        received = requests * (prefill + steps * per_token)
        path = run / "cells" / f"{LOAD}__{shape}" / "cell.json"
        edit(path, lambda c, received=received: offload(c, "uva", received))
    r = rows_of(run)[0]["128x32"]
    assert r["pcie_bytes_per_output_token_measured"] == pytest.approx(per_token)
    assert (metrics.TRAFFIC_MISMATCH not in r["warnings"]) == good


def test_prefetched_weights_are_read_from_gpu_memory(run):
    plain = rows_of(run)[0]["128x32"]["hbm_read_gbps_nominal"]
    path = run / "cells" / f"{LOAD}__128x32" / "cell.json"
    edit(path, lambda c: offload(c, "prefetch", 0))
    assert rows_of(run)[0]["128x32"]["hbm_read_gbps_nominal"] == pytest.approx(plain)
    edit(path, lambda c: offload(c, "uva", 0))
    assert rows_of(run)[0]["128x32"]["hbm_read_gbps_nominal"] == pytest.approx(plain - 50)  # 1 GB x 50/s


def test_measured_power_survives_a_resume_without_power(run):
    edit(run / "environment.json", lambda e: e.update(no_server_power="switched off"))
    assert rows_of(run)[0]["128x1"]["server_avg_power_w"] == pytest.approx(500)
    (run / "node.csv").unlink()
    r = rows_of(run)[0]["128x1"]
    assert r["server_avg_power_w"] is None and "switched off" in r["null_reasons"]


def test_other_gpus_and_impossible_values_are_flagged(run):
    edit(run / "environment.json", lambda e: e["gpu"].update(gpus_in_server=3))
    edit(run / "cells" / f"{LOAD}__128x32" / "cell.json", lambda c: c.update(read_bytes=50_000_000_000))
    r = rows_of(run)[0]["128x32"]
    assert "include 2 other GPU(s)" in r["warnings"]
    assert "above the GPU's peak" in r["warnings"]


def test_a_clock_that_goes_back_is_flagged(run):
    with open(run / "node.csv", "a") as out:
        out.write("1105.5,900\n1198,500\n")
    assert "clock went backwards" in rows_of(run)[0]["128x32"]["warnings"]


def test_unsteady_cells_are_flagged(run):
    path = run / "cells" / f"{LOAD}__128x32" / "requests.jsonl.gz"
    with gzip.open(path, "wt") as out:
        out.writelines(json.dumps(request(2 * i, 0.1 * (1 + i % 2), 0.02, 32)) + "\n" for i in range(5))
    r = rows_of(run)[0]["128x32"]
    assert r["cv_flag"] is True
    assert "ttft_s varies" in r["warnings"]


def test_summary_and_report(run):
    report.rebuild(run)
    with open(run / "summary.csv", newline="") as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0]) == [*metrics.COLUMNS, "fake"]
    assert all(r["fake"] == "True" for r in rows)
    for r in rows:  # an empty metric always has its reason
        for name in metrics.LATENCIES + metrics.ENERGIES:
            assert r[name] or name in r["null_reasons"], name
    text = (run / "report.md").read_text()
    assert "FAKE RUN" in text
    assert "nominal" in text


def test_percentile_matches_numpy_definition():
    assert metrics.percentile([1, 2, 3, 4], 0.5) == 2.5
    assert metrics.percentile([4, 1, 3, 2], 0.99) == pytest.approx(3.97)
