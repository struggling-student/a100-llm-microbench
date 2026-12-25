"""Checks the server before anything is measured. Every failure names the command that fixes it."""

from __future__ import annotations

import platform
import shutil
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import capacity, config, energy, telemetry

DRIVER_MIN = 580  # the vLLM 0.34.0 wheel is a CUDA 13 build
DRIVER_FIX = f"sudo apt install nvidia-driver-{DRIVER_MIN}-server && sudo reboot"
RESULTS_BYTES = 3e9
HOST_OVERHEAD_BYTES = 12e9  # the engine process itself
PINNED_ROUNDING = 1.25  # PyTorch rounds each pinned block up to a power of two


@dataclass
class Check:
    status: str  # ok, warn, FAIL, skip
    name: str
    detail: str
    fix: str = ""

    def line(self) -> str:
        text = f"  {self.status:<5}{self.name:<16}{self.detail}"
        return f"{text}\n       {'':<16}-> {self.fix}" if self.fix else text


def _os_release() -> str:
    try:
        return platform.freedesktop_os_release().get("PRETTY_NAME", "unknown")
    except OSError:
        return platform.platform()


def missing_checkpoints(names: list[str]) -> list[str]:
    from .download import is_complete

    return [key for key in config.checkpoints_for(names) if not is_complete(key)]


def check_gpu(gpu) -> list[Check]:
    checks = []
    driver = gpu.driver_version()
    if int(driver.split(".")[0]) >= DRIVER_MIN:
        checks.append(Check("ok", "driver", driver))
    else:
        checks.append(
            Check(
                "FAIL", "driver", f"{driver} is too old, {DRIVER_MIN} or newer is needed (CUDA 13)",
                DRIVER_FIX,
            )
        )  # fmt: skip
    total = gpu.memory_total_bytes()
    size = f"{gpu.name}, {total / capacity.GIB:.0f} GiB"
    if "RTX 6000" not in gpu.name:
        checks.append(Check("FAIL", "GPU", f"{size}: this branch is for the RTX 6000", "nvidia-smi -L"))
    elif abs(total - capacity.GPU_BYTES) > 2 * capacity.GIB:
        checks.append(Check("warn", "GPU", f"{size}: planned for 22.5 GiB (24 GB with ECC on)"))
    else:
        checks.append(Check("ok", "GPU", size))
    if gpu.mig_enabled():
        fix = f"sudo nvidia-smi -i {gpu.index} -mig 0"
        checks.append(Check("FAIL", "MIG", "on: the GPU is partitioned", fix))
    else:
        checks.append(Check("ok", "MIG", "off"))
    pids = gpu.processes()
    used = gpu.memory_used_bytes()
    if pids:
        listed = " ".join(map(str, pids))
        checks.append(
            Check("FAIL", "GPU free", f"in use by process {listed}", f"ps -fp {listed}   (then stop it)")
        )
    elif used > 1.5e9:
        detail = f"{used / 1e9:.1f} GB already in use"
        checks.append(Check("FAIL", "GPU free", detail, "nvidia-smi   (find what uses it and stop it)"))
    else:
        checks.append(Check("ok", "GPU free", "no other process"))
    others = {i: gpu.processes(i) for i in range(gpu.count) if i != gpu.index}
    busy = " ".join(str(pid) for pids in others.values() for pid in pids)
    if busy:
        # On main this fails, because the server's power is measured there. Here it is another user's job.
        checks.append(Check("warn", "other GPUs", "another job is using one: timings can vary more"))
    elif others:
        detail = f"{len(others)} more in this server: all idle"
        checks.append(Check("warn", "other GPUs", detail))
    info = gpu.info()
    link = f"up to gen {info['pcie_gen_max_system']} x{info['pcie_width_max']}, now x{info['pcie_width_now']}"
    slow = (info["pcie_gen_max_system"] or 0) < 4 or (info["pcie_width_now"] or 0) < 16
    note = (
        ": slower than gen 4 x16, offload results will show it" if slow else " (speed is judged under load)"
    )
    checks.append(Check("warn" if slow else "ok", "PCIe link", link + note))
    return checks


def numa_node(gpu) -> tuple[int | None, str]:
    """The node to bind to, and why it is none or not the GPU's own."""
    local, why = telemetry.gpu_numa_node(gpu.bus_id())
    if local is None:
        return None, why
    node = telemetry.node_in_allocation(local)
    if node is None:
        return None, "this job has no CPU on any node"
    return node, "" if node == local else f"the GPU is on node {local}, where this job has no CPU"


def host_bytes_needed(offload_gib: float) -> float:
    return offload_gib * capacity.GIB * PINNED_ROUNDING + HOST_OVERHEAD_BYTES


def fits_on_node(node: int, offload_gib: float) -> bool:
    """The nodes have 32 GB each, so a strict binding would kill a load that offloads more than that."""
    memory = telemetry.node_memory(node)
    return memory is None or memory["free"] + memory["cache"] >= host_bytes_needed(offload_gib)


def check_numa(gpu, names: list[str]) -> list[Check]:
    node, why = numa_node(gpu)
    if node is None:
        return [Check("warn", "NUMA", f"runs without binding: {why}")]
    if shutil.which("numactl") is None:
        return [Check("FAIL", "NUMA", "numactl is not installed", "sudo apt install numactl")]
    checks = [Check("warn" if why else "ok", "NUMA", f"binds to node {node}" + (f": {why}" if why else ""))]
    need = host_bytes_needed(max(load.offload_gib for load in config.build_plan(names).loads))
    memory = telemetry.node_memory(node)
    if memory:
        available = memory["free"] + memory["cache"]
        detail = f"{available / 1e9:.0f} GB available on node {node}, {need / 1e9:.0f} needed"
        good = available >= need
        detail += "" if good else ": loads that do not fit run without binding"
        checks.append(Check("ok" if good else "warn", "RAM", detail))
    return checks


def check_disk(names: list[str]) -> Check:
    need = sum(config.checkpoint_bytes(key) for key in missing_checkpoints(names)) + RESULTS_BYTES
    free = shutil.disk_usage(config.ROOT).free
    detail = f"{free / 1e9:.0f} GB free, {need / 1e9:.0f} still needed here"
    if free >= need:
        return Check("ok", "disk", detail)
    return Check("FAIL", "disk", detail, f"df -h {config.ROOT}   (free space, or clone to a larger disk)")


def check_ipmi() -> Check:
    if shutil.which("ipmitool") is None:
        return Check("FAIL", "server power", "ipmitool is not installed", "sudo apt install ipmitool")
    watts, why = telemetry.read_ipmi_once()
    if watts:
        return Check("ok", "server power", f"{watts} W")
    fix = "sudo modprobe -a ipmi_si ipmi_devintf && sudo ipmitool dcmi power reading"
    if "sudo" in why and "password" in why:
        fix = "sudo -v   (then run this again)"
    return Check("FAIL", "server power", why, fix)


def measure_refresh(seconds: float = 20) -> Check:
    """How often the BMC's reading really changes. Some refresh far more slowly than they are read."""
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "node.csv"
        sampler = telemetry.NodePower(path)
        sampler.start()
        time.sleep(seconds)
        sampler.stop()
        times, watts = telemetry.Series(path).column("power_w")
    if len(times) < 5:
        fix = "sudo scripts/node_power.sh"
        return Check("FAIL", "power refresh", f"{len(times)} readings in {seconds:.0f} s", fix)
    every = (times[-1] - times[0]) / (len(times) - 1)
    changed = energy.refresh_interval_s(times, watts)
    text = f"read every {every:.2f} s, "
    if changed is None:
        return Check(
            "warn", "power refresh", text + "but the value hardly changed (normal on an idle server)"
        )
    text += f"value changes every {changed:.2f} s"
    return Check("warn" if changed > 2 else "ok", "power refresh", text)


def run_checks(names: list[str], gpu, server_power: bool = True) -> list[Check]:
    release = _os_release()
    checks = [Check("ok" if "Ubuntu" in release else "warn", "system", release)]
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        checks.append(Check("FAIL", "platform", f"{platform.system()} {platform.machine()}",
                            "use the Linux x86_64 server"))  # fmt: skip
    if shutil.which("tmux") is None:
        checks.append(Check("warn", "tmux", "not installed; the run ends if your connection drops"))
    if gpu is not None:
        checks += check_gpu(gpu)
        checks += check_numa(gpu, names)
    checks.append(check_disk(names))
    if server_power:
        checks.append(check_ipmi())
    return checks


def show(checks: list[Check]) -> bool:
    """Print the checks. True if none failed."""
    for check in checks:
        print(check.line(), flush=True)
    return not any(c.status == "FAIL" for c in checks)


def doctor(names: list[str]) -> int:
    print("Checking this server\n")
    gpu, good = None, True
    try:
        gpu = telemetry.Gpu()
    except config.UserError as exc:
        good = show([Check("FAIL", "driver", str(exc), DRIVER_FIX)])
        show([Check("skip", "GPU, NUMA, RAM", "checked once the driver works")])
    # Never sudo on the cluster: it has no root for us, and each try is reported to its administrators.
    checks = run_checks(names, gpu, server_power=False)
    good = show(checks) and good
    missing = missing_checkpoints(names)
    if missing:
        size = sum(map(config.checkpoint_bytes, missing)) / 1e9
        print(f"\n{len(missing)} checkpoints ({size:.0f} GB) are not downloaded yet: ./bench download")
    if good:
        print("\nReady.")
    else:
        print("\nFix the lines marked FAIL, then run ./bench doctor again.")
    return 0 if good else 1
