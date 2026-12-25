"""Everything that reads hardware: the GPU through NVML, and the whole server through its BMC."""

from __future__ import annotations

import contextlib
import csv
import itertools
import os
import subprocess
import threading
import time
from bisect import bisect_left, bisect_right
from pathlib import Path

from .config import ROOT, UserError

GPU_COLUMNS = [
    "epoch", "power_w", "memory_used_mib", "gpu_util_pct", "mem_util_pct", "sm_mhz", "mem_mhz", "temp_c",
    "throttle_reasons", "pcie_gen", "pcie_width", "pcie_tx_kbps", "pcie_rx_kbps",
    "energy_mj", "pcie_tx_bytes", "pcie_rx_bytes",
]  # fmt: skip

# NVML clock event bits. Idle (0x1) and application clocks (0x2) are normal and not reported.
THROTTLE_BITS = {
    0x4: "power cap", 0x8: "hardware slowdown", 0x10: "sync boost", 0x20: "software thermal",
    0x40: "hardware thermal", 0x80: "power brake", 0x200: "board limit", 0x400: "reliability",
}  # fmt: skip


def choose_gpu(names: list[str], visible: str | None = None) -> int:
    """The GPU that Slurm gave to this job, else the first RTX 6000, else GPU 0.

    Some nodes show all their GPUs to every job, so taking the first one could disturb someone else's.
    """
    first = (visible or "").split(",")[0]
    if first.isdigit() and int(first) < len(names):
        return int(first)
    return next((i for i, name in enumerate(names) if "RTX 6000" in name), 0)


class Gpu:
    """One GPU through NVML. A counter it does not support reads as None and is listed in `unsupported`."""

    def __init__(self) -> None:
        import pynvml as nv

        self.nv = nv
        self.unsupported: dict[str, str] = {}
        try:
            nv.nvmlInit()
            count = nv.nvmlDeviceGetCount()
        except nv.NVMLError as exc:
            raise UserError(f"The NVIDIA driver does not answer ({exc})") from exc
        if count == 0:
            raise UserError("No NVIDIA GPU found. Check with: nvidia-smi")
        names = [self._text(nv.nvmlDeviceGetName(nv.nvmlDeviceGetHandleByIndex(i))) for i in range(count)]
        self.count = count
        self.index = choose_gpu(names, os.environ.get("CUDA_VISIBLE_DEVICES"))
        self.name = names[self.index]
        self.handle = nv.nvmlDeviceGetHandleByIndex(self.index)

    @staticmethod
    def _text(value) -> str:
        return value.decode() if isinstance(value, bytes) else str(value)

    def _try(self, label: str, call, *args):
        try:
            return call(*args)
        except (self.nv.NVMLError, AttributeError) as exc:
            self.unsupported.setdefault(label, str(exc))
            return None

    def _memory(self):
        nv = self.nv
        try:  # version 2 separates the driver's reserved memory from what processes use
            return nv.nvmlDeviceGetMemoryInfo(self.handle, version=nv.nvmlMemory_v2)
        except (nv.NVMLError, AttributeError, TypeError):
            return nv.nvmlDeviceGetMemoryInfo(self.handle)

    def memory_used_bytes(self) -> int:
        return self._memory().used

    def memory_total_bytes(self) -> int:
        return self._memory().total

    def energy_mj(self) -> int | None:
        return self._try("energy counter", self.nv.nvmlDeviceGetTotalEnergyConsumption, self.handle)

    def pcie_bytes(self) -> tuple[int | None, int | None]:
        """Cumulative (sent, received) bytes as seen by the GPU. Received is host to GPU."""
        nv = self.nv
        fields = [nv.NVML_FI_DEV_PCIE_COUNT_TX_BYTES, nv.NVML_FI_DEV_PCIE_COUNT_RX_BYTES]
        values = self._try("PCIe byte counters", nv.nvmlDeviceGetFieldValues, self.handle, fields)
        if values is None:
            return None, None
        out = []
        for value in values:
            if value.nvmlReturn != nv.NVML_SUCCESS:
                self.unsupported.setdefault("PCIe byte counters", f"NVML return code {value.nvmlReturn}")
                out.append(None)
            elif value.valueType != nv.NVML_VALUE_TYPE_UNSIGNED_LONG_LONG:
                # A 32-bit counter would wrap several times per second here.
                self.unsupported.setdefault("PCIe byte counters", f"value type {value.valueType}, not 64-bit")
                out.append(None)
            else:
                out.append(int(value.value.ullVal))
        return out[0], out[1]

    def sample(self) -> dict:
        nv, h = self.nv, self.handle
        util = self._try("utilisation", nv.nvmlDeviceGetUtilizationRates, h)
        power = self._try("power", nv.nvmlDeviceGetPowerUsage, h)
        tx, rx = self.pcie_bytes()
        return {
            "power_w": None if power is None else power / 1000,
            "memory_used_mib": round(self.memory_used_bytes() / 2**20),
            "gpu_util_pct": util and util.gpu,
            "mem_util_pct": util and util.memory,
            "sm_mhz": self._try("SM clock", nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_SM),
            "mem_mhz": self._try("memory clock", nv.nvmlDeviceGetClockInfo, h, nv.NVML_CLOCK_MEM),
            "temp_c": self._try("temperature", nv.nvmlDeviceGetTemperature, h, nv.NVML_TEMPERATURE_GPU),
            "throttle_reasons": self._try(
                "throttle reasons", nv.nvmlDeviceGetCurrentClocksThrottleReasons, h
            ),
            "pcie_gen": self._try("PCIe generation", nv.nvmlDeviceGetCurrPcieLinkGeneration, h),
            "pcie_width": self._try("PCIe width", nv.nvmlDeviceGetCurrPcieLinkWidth, h),
            "pcie_tx_kbps": self._try(
                "PCIe throughput", nv.nvmlDeviceGetPcieThroughput, h, nv.NVML_PCIE_UTIL_TX_BYTES
            ),
            "pcie_rx_kbps": self._try(
                "PCIe throughput", nv.nvmlDeviceGetPcieThroughput, h, nv.NVML_PCIE_UTIL_RX_BYTES
            ),
            "energy_mj": self.energy_mj(),
            "pcie_tx_bytes": tx,
            "pcie_rx_bytes": rx,
        }

    def processes(self, index: int | None = None) -> list[int]:
        handle = self.handle if index is None else self.nv.nvmlDeviceGetHandleByIndex(index)
        found = self._try("process list", self.nv.nvmlDeviceGetComputeRunningProcesses, handle)
        return [p.pid for p in found or []]

    def mig_enabled(self) -> bool:
        mode = self._try("MIG mode", self.nv.nvmlDeviceGetMigMode, self.handle)
        return bool(mode and mode[0])

    def bus_id(self) -> str:
        """The PCI address as sysfs writes it, for example 0000:65:00.0."""
        raw = self._text(self.nv.nvmlDeviceGetPciInfo(self.handle).busId)
        domain, rest = raw.split(":", 1)
        return f"{domain[-4:]}:{rest}".lower()

    def driver_version(self) -> str:
        return self._text(self.nv.nvmlSystemGetDriverVersion())

    def info(self) -> dict:
        nv, h = self.nv, self.handle
        limit = self._try("power limit", nv.nvmlDeviceGetEnforcedPowerLimit, h)
        persistence = self._try("persistence mode", nv.nvmlDeviceGetPersistenceMode, h)
        ecc = self._try("ECC mode", nv.nvmlDeviceGetEccMode, h)
        return {
            "name": self.name,
            "index": self.index,
            "gpus_in_server": self.count,
            "bus_id": self.bus_id(),
            "driver": self.driver_version(),
            "memory_total_bytes": self.memory_total_bytes(),
            "power_limit_w": None if limit is None else limit / 1000,
            "persistence_mode": None if persistence is None else bool(persistence),
            "ecc_enabled": None if ecc is None else bool(ecc[0]),
            "max_sm_mhz": self._try("max SM clock", nv.nvmlDeviceGetMaxClockInfo, h, nv.NVML_CLOCK_SM),
            "pcie_gen_max_gpu": self._try("max PCIe", nv.nvmlDeviceGetGpuMaxPcieLinkGeneration, h),
            "pcie_gen_max_system": self._try("max PCIe", nv.nvmlDeviceGetMaxPcieLinkGeneration, h),
            "pcie_width_max": self._try("max PCIe", nv.nvmlDeviceGetMaxPcieLinkWidth, h),
            "pcie_width_now": self._try("PCIe width", nv.nvmlDeviceGetCurrPcieLinkWidth, h),
        }


class GpuSampler:
    """Background thread: about ten GPU samples per second into gpu.csv, for the whole campaign."""

    def __init__(self, gpu, path: Path, interval_s: float = 0.1) -> None:
        self.gpu, self.path, self.interval_s = gpu, path, interval_s
        self.error: str | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="gpu-sampler", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def _run(self) -> None:
        new = not self.path.exists()
        with open(self.path, "a", newline="") as handle:
            writer = csv.DictWriter(handle, GPU_COLUMNS)
            if new:
                writer.writeheader()
            flushed = time.monotonic()
            while not self._stop.is_set():
                began = time.monotonic()
                try:
                    writer.writerow({"epoch": f"{time.time():.6f}", **self.gpu.sample()})
                except Exception as exc:  # one bad sample must not end the telemetry of a long campaign
                    self.error = f"{type(exc).__name__}: {exc}"
                if began - flushed > 1:
                    handle.flush()
                    flushed = began
                self._stop.wait(max(0.0, self.interval_s - (time.monotonic() - began)))

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=5)


class NodePower:
    """Runs scripts/node_power.sh once, as root, for the whole campaign.

    The script ends by itself when our end of its input pipe closes, so it cannot outlive this process.
    """

    def __init__(self, path: Path, command: list[str] | None = None, env: dict | None = None) -> None:
        self.path, self.env = path, env
        script = str(ROOT / "scripts" / "node_power.sh")
        self.command = command or [*sudo_prefix(), script]
        self.process: subprocess.Popen | None = None

    def start(self) -> None:
        mode = "ab" if self.path.exists() else "wb"
        with open(self.path, mode) as out, open(self.path.with_suffix(".err"), "ab") as err:
            self.process = subprocess.Popen(
                self.command, stdin=subprocess.PIPE, stdout=out, stderr=err, env=self.env
            )

    def alive(self) -> bool:
        return self.process is not None and self.process.poll() is None

    def stop(self) -> None:
        if self.process is None:
            return
        self.process.stdin.close()
        try:
            self.process.wait(timeout=8)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(PermissionError):  # sudo belongs to root
                self.process.terminate()
        errors = self.path.with_suffix(".err")
        if errors.exists() and errors.stat().st_size == 0:
            errors.unlink()


def sudo_prefix() -> list[str]:
    return [] if os.geteuid() == 0 else ["sudo", "-n"]


def ask_for_sudo() -> bool:
    """Ask for the password once, now, so nothing asks again hours later."""
    if os.geteuid() == 0:
        return True
    try:  # some users may use sudo without a password, and yet "sudo -v" would ask for one
        if subprocess.run(["sudo", "-n", "true"], capture_output=True).returncode == 0:
            return True
    except FileNotFoundError:
        return False
    print("Reading the server's power needs root. sudo may ask for your password once.", flush=True)
    return subprocess.run(["sudo", "-v"]).returncode == 0


def read_ipmi_once() -> tuple[int | None, str]:
    """One reading, with the reason when there is none."""
    try:
        done = subprocess.run(
            [*sudo_prefix(), "ipmitool", "dcmi", "power", "reading"],
            capture_output=True, text=True, timeout=15, env={**os.environ, "LC_ALL": "C"},
        )  # fmt: skip
    except FileNotFoundError:
        return None, "ipmitool or sudo is not installed"
    except subprocess.TimeoutExpired:
        return None, "ipmitool did not answer within 15 s"
    for line in done.stdout.splitlines():
        if "Instantaneous" in line:
            words = line.split()
            if len(words) > 3 and words[3].isdigit() and int(words[3]) > 0:
                return int(words[3]), ""
    text = (done.stderr or done.stdout).strip().splitlines()
    return None, text[-1] if text else "ipmitool printed no power reading"


class Series:
    """A CSV of samples in time order, with fast access to a window."""

    def __init__(self, path: Path) -> None:
        self.rows: list[dict] = []
        if path.exists():
            with open(path, newline="") as handle:
                for row in csv.DictReader(handle):
                    try:
                        parsed = {k: float(v) if v not in ("", None) else None for k, v in row.items() if k}
                    except ValueError:
                        continue  # a line cut short by a crash, or a second header after a resume
                    if parsed.get("epoch") is not None:
                        self.rows.append(parsed)
        epochs = [r["epoch"] for r in self.rows]
        self.clock_went_back = any(b < a for a, b in itertools.pairwise(epochs))
        self.rows.sort(key=lambda r: r["epoch"])
        self.times = [r["epoch"] for r in self.rows]

    def window(self, start: float, end: float) -> list[dict]:
        return self.rows[bisect_left(self.times, start) : bisect_right(self.times, end)]

    def column(self, name: str) -> tuple[list[float], list[float]]:
        pairs = [(r["epoch"], r[name]) for r in self.rows if r.get(name) is not None]
        return [p[0] for p in pairs], [p[1] for p in pairs]


# NUMA: which node the GPU hangs on, and where memory really is.


def gpu_numa_node(bus_id: str, sysfs: Path = Path("/sys")) -> tuple[int | None, str]:
    """The GPU's local node, or None with the reason for running without binding."""
    nodes = [p for p in (sysfs / "devices/system/node").glob("node[0-9]*")]
    if len(nodes) < 2:
        return None, "the server has a single NUMA node"
    try:
        node = int((sysfs / "bus/pci/devices" / bus_id / "numa_node").read_text())
    except (OSError, ValueError):
        return None, f"no NUMA information for PCI device {bus_id}"
    if node < 0:
        return None, "the firmware does not report the GPU's NUMA node"
    return node, ""


def node_in_allocation(node: int, sysfs: Path = Path("/sys"), cpus: set[int] | None = None) -> int | None:
    """`node` if this job may use its CPUs, else the closest node where it may, else None.

    Slurm hands out CPUs without looking at the GPU. numactl could still move the engine to the GPU's node,
    but those CPUs belong to other users.
    """
    cpus = os.sched_getaffinity(0) if cpus is None else cpus
    ours = []
    for folder in (sysfs / "devices/system/node").glob("node[0-9]*"):
        ranges = (x.split("-") for x in (folder / "cpulist").read_text().strip().split(",") if x)
        if any(cpus.intersection(range(int(r[0]), int(r[-1]) + 1)) for r in ranges):
            ours.append(int(folder.name.removeprefix("node")))
    distances = (sysfs / f"devices/system/node/node{node}/distance").read_text().split()
    return min(ours, key=lambda n: (int(distances[n]), n), default=None)


def node_memory(node: int, sysfs: Path = Path("/sys")) -> dict | None:
    """Bytes on one node: total, free, page cache, and used by programs and drivers."""
    try:
        lines = (sysfs / f"devices/system/node/node{node}/meminfo").read_text().splitlines()
    except OSError:
        return None
    kib = {parts[2].rstrip(":"): int(parts[3]) for parts in (x.split() for x in lines) if len(parts) > 3}
    cache = kib.get("Active(file)", 0) + kib.get("Inactive(file)", 0)
    out = {"total": kib["MemTotal"], "free": kib["MemFree"], "cache": cache}
    out["used"] = out["total"] - out["free"] - out["cache"]
    return {k: v * 1024 for k, v in out.items()}


def process_memory_by_node(pid: int) -> dict[int, int]:
    """Private memory of a process per node. Memory pinned by the GPU driver is not listed here."""
    total: dict[int, int] = {}
    try:
        lines = Path(f"/proc/{pid}/numa_maps").read_text().splitlines()
    except OSError:
        return total
    for line in lines:
        if "file=" in line:
            continue
        fields = dict(x.split("=", 1) for x in line.split() if "=" in x)
        page = int(fields.get("kernelpagesize_kB", 4)) * 1024
        for key, value in fields.items():
            if key[0] == "N" and key[1:].isdigit():
                total[int(key[1:])] = total.get(int(key[1:]), 0) + int(value) * page
    return total
