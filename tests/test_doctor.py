"""Checks that depend on whether the server's power is measured."""

import pytest

from a100_llm_microbench import doctor
from a100_llm_microbench.fake_engine import FakeGpu


@pytest.mark.parametrize(("server_power", "status"), [(True, "FAIL"), (False, "warn")])
def test_a_busy_neighbour_only_matters_for_the_servers_power(monkeypatch, server_power, status):
    monkeypatch.setattr(FakeGpu, "count", 2)
    monkeypatch.setattr(FakeGpu, "driver_version", lambda self: "580.1")
    monkeypatch.setattr(FakeGpu, "processes", lambda self, index=None: [123] if index == 1 else [])
    checks = {c.name: c for c in doctor.check_gpu(FakeGpu(), server_power)}
    assert checks["other GPUs"].status == status
    assert checks["GPU free"].status == "ok"
