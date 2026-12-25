"""Hardware readings from files and from a fake NVML."""

import types

from a100_llm_microbench import telemetry
from a100_llm_microbench.campaign import root_cause

BUS = "0000:65:00.0"


def sysfs(root, nodes, gpu_node):
    for i in range(nodes):
        (root / f"devices/system/node/node{i}").mkdir(parents=True)
    device = root / "bus/pci/devices" / BUS
    device.mkdir(parents=True)
    (device / "numa_node").write_text(f"{gpu_node}\n")
    return root


def test_numa_node(tmp_path):
    assert telemetry.gpu_numa_node(BUS, sysfs(tmp_path / "a", 2, 1)) == (1, "")
    node, why = telemetry.gpu_numa_node(BUS, sysfs(tmp_path / "b", 2, -1))
    assert node is None and "does not report" in why
    node, why = telemetry.gpu_numa_node(BUS, sysfs(tmp_path / "c", 1, 0))
    assert node is None and "single" in why
    assert telemetry.gpu_numa_node("0000:01:00.0", tmp_path / "a")[0] is None


def test_the_40_gb_card_is_chosen():
    gib = 2**30
    names = ["Quadro", "NVIDIA A100 80GB PCIe", "NVIDIA A100-PCIE-40GB"]
    assert telemetry.choose_gpu(names, [8 * gib, 80 * gib, 40 * gib], [0, 1, 2]) == 2
    assert telemetry.choose_gpu(["Quadro"], [8 * gib], [0]) == 0


def test_only_the_gpu_of_the_job_is_used():
    uuids = ["GPU-aaaa-1", "GPU-bbbb-2", "GPU-cccc-3"]
    assert telemetry.visible_gpus(None, uuids) == telemetry.visible_gpus("", uuids) == [0, 1, 2]
    assert telemetry.visible_gpus("2", uuids) == [2]
    assert telemetry.visible_gpus("GPU-bbbb", uuids) == [1]
    assert telemetry.visible_gpus("3", uuids[:1]) == [0]  # NVML sees only the job's GPU, renumbered
    names, sizes = ["NVIDIA A100-SXM4-40GB"] * 3, [40 * 2**30] * 3
    assert telemetry.choose_gpu(names, sizes, telemetry.visible_gpus("2", uuids)) == 2


def test_node_memory(tmp_path):
    folder = tmp_path / "devices/system/node/node1"
    folder.mkdir(parents=True)
    values = {"MemTotal": 1000, "MemFree": 600, "Active(file)": 50, "Inactive(file)": 50}
    folder.joinpath("meminfo").write_text("".join(f"Node 1 {k}: {v} kB\n" for k, v in values.items()))
    memory = telemetry.node_memory(1, tmp_path)
    assert memory == {"total": 1024000, "free": 614400, "cache": 102400, "used": 307200}


def test_series_survives_a_cut_line_and_a_second_header(tmp_path):
    path = tmp_path / "node.csv"
    path.write_text("epoch,power_w\n1.5,100\n2.5,1\nepoch,power_w\n3.5,\n4.5,200\n5.")
    assert telemetry.Series(path).column("power_w") == ([1.5, 2.5, 4.5], [100, 1, 200])


def fake_nvml(value_type, code=0):
    class NVMLError(Exception):
        pass

    value = types.SimpleNamespace(
        nvmlReturn=code, valueType=value_type, value=types.SimpleNamespace(ullVal=7)
    )
    return types.SimpleNamespace(
        NVMLError=NVMLError, NVML_SUCCESS=0, NVML_VALUE_TYPE_UNSIGNED_LONG_LONG=3,
        NVML_FI_DEV_PCIE_COUNT_TX_BYTES=197, NVML_FI_DEV_PCIE_COUNT_RX_BYTES=198,
        nvmlDeviceGetFieldValues=lambda handle, fields: [value for _ in fields],
    )  # fmt: skip


def test_pcie_counters():
    for value_type, code, expected in [(3, 0, (7, 7)), (3, 3, (None, None)), (1, 0, (None, None))]:
        gpu = telemetry.Gpu.__new__(telemetry.Gpu)
        gpu.nv, gpu.handle, gpu.unsupported = fake_nvml(value_type, code), None, {}
        assert gpu.pcie_bytes() == expected
        assert bool(gpu.unsupported) == (expected == (None, None))


def test_root_cause(tmp_path):
    log = tmp_path / "engine.log"
    log.write_text(
        "old run: ValueError: from an earlier attempt\n"
        "WARNING ImportError: optional thing\n"
        "ERROR 12-22 [core.py:1] torch.OutOfMemoryError: CUDA out of memory. Tried 2 GiB\n"
        "RuntimeError: Engine core initialization failed. See root cause above.\n"
    )
    offset = log.read_text().index("WARNING")
    vague = "RuntimeError: Engine core initialization failed. See root cause above."
    assert root_cause(log, offset, vague) == "OutOfMemoryError: CUDA out of memory. Tried 2 GiB"
    assert root_cause(log, offset, "RuntimeError: clear") == "RuntimeError: clear"
