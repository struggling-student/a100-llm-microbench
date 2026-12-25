"""Whole campaigns with the fake engine: failures, resume, Ctrl-C, and nothing left running."""

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import pytest

from a100_llm_microbench import campaign, config, metrics
from a100_llm_microbench.config import ROOT

BENCH = [sys.executable, "-m", "a100_llm_microbench.cli"]


class Bench:
    """Runs ./bench commands and removes what they wrote."""

    def __init__(self):
        self.made = []

    def start(self, *args, faults=""):
        env = {**os.environ, "A100_BENCH_FAKE_FAULTS": faults, "PYTHONUNBUFFERED": "1"}
        return subprocess.Popen(
            [*BENCH, *args], cwd=ROOT, env=env, text=True, start_new_session=True,
            preexec_fn=lambda: signal.signal(signal.SIGINT, signal.SIG_DFL),  # shells ignore it for "&" jobs
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        )  # fmt: skip

    def note(self, text):
        path = ROOT / re.search(r"Results: (\S+)", text)[1]
        self.made.append(path)
        return path

    def run(self, *args, faults=""):
        process = self.start(*args, faults=faults)
        text = process.communicate(timeout=120)[0]
        return process.returncode, text

    def campaign(self, *args, faults=""):
        code, text = self.run(*args, "--fake", faults=faults)
        path = self.note(text)
        rows, _ = metrics.compute(path)
        return code, text, path, {r["cell"]: r for r in rows}


@pytest.fixture
def bench():
    tool = Bench()
    yield tool
    for path in tool.made:
        shutil.rmtree(path, ignore_errors=True)
        (ROOT / f"FAKE_{path.name}.tar.gz").unlink(missing_ok=True)


def descendants(pid):
    listing = subprocess.run(["ps", "-axo", "pid=,ppid="], capture_output=True, text=True).stdout
    pairs = [tuple(map(int, line.split())) for line in listing.splitlines()]
    found, todo = [], [pid]
    while todo:
        parent = todo.pop()
        children = [p for p, pp in pairs if pp == parent]
        found += children
        todo += children
    return found


def alive(pid):
    state = subprocess.run(["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True).stdout
    return bool(state.strip()) and not state.strip().startswith("Z")


def wait_until_gone(pids, seconds=8):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline and any(map(alive, pids)):
        time.sleep(0.1)
    return [p for p in pids if alive(p)]


def test_smoke(bench):
    code, text, path, rows = bench.campaign("smoke")
    assert code == 0, text
    assert "Everything works" in text
    assert len(rows) == 8 and all(r["status"] == "ok" for r in rows.values())
    for r in rows.values():
        assert r["server_avg_power_w"] == pytest.approx(500, rel=1e-3)
        assert r["gpu_avg_power_w"] == pytest.approx(200, rel=1e-2)
    for file in ("plan.json", "environment.json"):
        assert json.loads((path / file).read_text())["fake"] is True
    assert "FAKE RUN" in (path / "report.md").read_text()

    code, text = bench.run("pack", path.name)
    assert code == 1  # without --fake it is not even found among the real runs
    code, text = bench.run("pack", path.name, "--fake")
    assert code == 0 and f"Packed the run {path.name}" in text, text
    with tarfile.open(ROOT / f"FAKE_{path.name}.tar.gz") as archive:
        for member in archive.getmembers():
            assert str(Path.home()).encode() not in archive.extractfile(member).read(), member.name


def test_a_load_that_fails_does_not_stop_the_others(bench):
    code, _, _, rows = bench.campaign("smoke", faults="load-fail=__fp16")
    assert code == 1
    failed = {c for c, r in rows.items() if r["status"] == "failed"}
    assert failed == {"smoke__llama-3.2-1b__fp16__128x1", "smoke__llama-3.2-1b__fp16__128x32"}
    assert "fake load failure" in rows["smoke__llama-3.2-1b__fp16__128x1"]["warnings"]


def test_an_engine_that_dies_loses_one_cell(bench):
    target = "smoke__llama-3.2-1b__fp32__128x1"
    code, _, _, rows = bench.campaign("smoke", faults=f"crash={target}:")
    assert code == 1
    assert [c for c, r in rows.items() if r["status"] != "ok"] == [target]
    assert "exit status 42" in rows[target]["warnings"]
    after = rows["smoke__llama-3.2-1b__fp32__128x32"]
    assert after["decode_tps"] > 0 and after["gpu_j_per_output_token"] is None


def test_offload_falls_back_to_prefetch_once(bench):
    _, text, _, rows = bench.campaign("run", "--suite", "overflow", faults="uva-fail=overflow")
    assert "trying once more with prefetch" in text
    assert {r["status"] for r in rows.values()} == {"ok"}
    assert {r["offload_backend"] for r in rows.values()} == {"prefetch"}


def test_both_offload_backends_failing_still_finishes(bench):
    code, text, _, rows = bench.campaign("run", "--suite", "overflow", faults="load-fail=overflow")
    assert code == 0 and "0 of 4 cells finished" in text
    assert all("did not load" in r["warnings"] for r in rows.values())


def test_smoke_can_pass_without_server_power(bench):
    code, text, _, _ = bench.campaign("smoke", "--no-server-power")
    assert code == 0 and "skip server power" in text and "Everything works" in text, text


def test_missing_counters_are_reported_not_zero(bench):
    code, text, _, rows = bench.campaign("smoke", faults="no-pcie,no-energy")
    assert code == 1
    assert "FAIL GPU energy counter" in text
    assert "FAIL PCIe traffic matches" in text  # not measured is not a pass
    for r in rows.values():
        assert r["status"] == "ok"
        assert r["gpu_avg_power_w"] is None and r["gpu_energy_per_request_j"] is None
        assert r["pcie_source"] == "sampled throughput" or r["pcie_gbps_measured"] is None
        assert r["warnings"].count("PCIe byte counters not supported") == 1


def test_offload_without_traffic_fails_the_smoke_test(bench):
    code, text, _, rows = bench.campaign("smoke", faults="no-offload")
    assert code == 1
    assert "FAIL PCIe traffic matches the weights in host RAM" in text
    assert metrics.TRAFFIC_MISMATCH in rows["smoke__llama-3.2-1b__int8__offload0.5__128x32"]["warnings"]


def test_merged_items(bench):
    _, _, _, rows = bench.campaign("smoke", faults="merge=int8__128x32")
    r = rows["smoke__llama-3.2-1b__int8__128x32"]
    assert r["merged_requests"] == r["requests"]
    assert r["itl_p50_s"] is None and "merged stream items" in r["null_reasons"]
    assert r["ttft_s"] > 0 and r["decode_tps"] > 0


def start_and_wait_for_cells(bench, cells, *options):
    process = bench.start("run", "--suite", "control", "--fake", *options)
    seen = ""
    while seen.count("first token") < cells:
        line = process.stdout.readline()
        assert line, seen
        seen += line
    return process, bench.note(seen), descendants(process.pid)


def test_ctrl_c_then_resume(bench):
    process, path, children = start_and_wait_for_cells(bench, 1)
    assert len(children) >= 2  # the sampler and the engine
    os.killpg(process.pid, signal.SIGINT)
    text = process.communicate(timeout=30)[0]
    assert process.returncode == 130, text
    assert "Traceback" not in text
    assert f"--resume {path.name} --fake" in text
    assert wait_until_gone(children) == []
    done = {p: p.stat().st_mtime for p in path.glob("cells/*/requests.jsonl.gz")}
    assert 1 <= len(done) < 8

    code, text = bench.run("run", "--fake", "--resume", path.name)
    assert code == 0 and "8 of 8 cells finished" in text, text
    assert all(p.stat().st_mtime == t for p, t in done.items())  # finished cells were not run again
    rows, _ = metrics.compute(path)
    assert {r["status"] for r in rows} == {"ok"}
    assert "resumed at" in (path / "report.md").read_text()


def test_resume_keeps_the_run_without_server_power(bench):
    process, path, _ = start_and_wait_for_cells(bench, 1, "--no-server-power")
    os.killpg(process.pid, signal.SIGINT)
    process.communicate(timeout=30)
    code, text = bench.run("run", "--fake", "--resume", path.name)
    assert code == 0 and "Without server power, as before" in text, text
    rows, _ = metrics.compute(path)
    assert all(r["server_avg_power_w"] is None and "switched off" in r["null_reasons"] for r in rows)


def test_resume_without_a_name_finds_the_unfinished_run(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign, "results_root", lambda fake: tmp_path)
    plan = config.build_plan(["overflow"])
    cells = [load.cell_id(shape) for load, shape in plan.cells]
    for name, statuses in {
        "1_failed": ["ok", "ok", "ok", "failed"],
        "2_interrupted": ["ok", "ok"],
        "3_finished": ["ok"] * 4,
    }.items():
        (tmp_path / name).mkdir()
        config.write_json(tmp_path / name / "plan.json", {**plan.to_dict(), "fake": True})
        for cell, status in zip(cells, statuses, strict=False):
            (tmp_path / name / "cells" / cell).mkdir(parents=True)
            config.write_json(tmp_path / name / "cells" / cell / "cell.json", {"status": status})
    assert campaign._run_to_resume(True).name == "2_interrupted"
    shutil.rmtree(tmp_path / "2_interrupted")
    assert campaign._run_to_resume(True).name == "1_failed"
    shutil.rmtree(tmp_path / "1_failed")
    with pytest.raises(config.UserError, match="no unfinished run"):
        campaign._run_to_resume(True)


def test_time_left_after_a_resume_ignores_the_finished_cells(tmp_path, monkeypatch, capsys):
    plan = config.build_plan(["memory"])
    env = {"numa": {"node": None}, "events": []}
    run = campaign.Campaign(tmp_path, plan, None, False, env)
    run.total, run.estimated_total = len(plan.cells), campaign._estimate(plan)
    first, second = plan.loads[:2]
    monkeypatch.setattr(run, "pending", lambda load: [])
    run.estimated_done += campaign.capacity.estimate_load_s(first)
    run.run_load(first, tmp_path)  # everything in it was finished before
    assert run.estimated_done == run.estimated_before > 300
    run.progress(second, second.shapes[0], "")
    left = campaign._clock(run.estimated_total - run.estimated_done)
    assert f"about {left} left" in capsys.readouterr().out  # not scaled down to almost nothing
    assert campaign._corrected(1000, 400, 800) == 2000


def test_nothing_survives_a_killed_campaign(bench):
    process, _, children = start_and_wait_for_cells(bench, 1)
    process.kill()
    process.wait()
    assert wait_until_gone(children) == []


def test_plan_and_errors_are_plain(bench):
    code, text = bench.run("plan")
    assert code == 0 and "Total: 75 cells, 15 skipped" in text and "estimate" in text
    for args in (["run", "--suite", "nope"], ["report", "no-such-run"], ["doctor"]):
        code, text = bench.run(*args)
        assert code == 1 and "Traceback" not in text, text
