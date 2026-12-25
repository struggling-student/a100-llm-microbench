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


def test_the_gpu_of_the_job_is_chosen():
    two = ["Quadro RTX 6000", "Quadro RTX 6000"]
    assert telemetry.choose_gpu(two, "1") == 1
    assert telemetry.choose_gpu(two, "0") == 0
    assert telemetry.choose_gpu(["Tesla", *two]) == 1
    assert telemetry.choose_gpu(two[:1], "1") == 0  # the job sees only its own GPU, with a new number


def test_binding_stays_inside_the_allocation(tmp_path):
    for i, cpus in enumerate(["0,8", "2,10", "1,9", "3-4,11"]):
        folder = tmp_path / f"devices/system/node/node{i}"
        folder.mkdir(parents=True)
        (folder / "cpulist").write_text(cpus + "\n")
        (folder / "distance").write_text(" ".join(["10" if i == j else "16" if i // 2 == j // 2 else "28"
                                                   for j in range(4)]))  # fmt: skip
    assert telemetry.node_in_allocation(1, tmp_path, {2, 0}) == 1
    assert telemetry.node_in_allocation(1, tmp_path, {1, 0}) == 0  # same socket
    assert telemetry.node_in_allocation(1, tmp_path, {4}) == 3
    assert telemetry.node_in_allocation(1, tmp_path, set()) is None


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
