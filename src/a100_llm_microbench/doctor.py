"""Checks the server before anything is measured. Every failure names the command that fixes it."""

from __future__ import annotations

import os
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


def check_gpu(gpu, server_power: bool = True) -> list[Check]:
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
    if "A100" not in gpu.name:
        checks.append(Check("FAIL", "GPU", f"{size}: this benchmark is for the A100 40 GB", "nvidia-smi -L"))
    elif abs(total - capacity.GPU_BYTES) > 2 * capacity.GIB:
        checks.append(Check("warn", "GPU", f"{size}: planned for 40 GiB, results will not be comparable"))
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
    if busy and not server_power:
        checks.append(Check("warn", "other GPUs", "another GPU is working: timings can vary more"))
    elif busy:
        detail = "another GPU is working, and its power would be counted as the server's"
        checks.append(Check("FAIL", "other GPUs", detail, f"ps -fp {busy}   (then stop it)"))
    elif others:
        detail = f"{len(others)} more in this server: their idle power is part of the server's"
        checks.append(Check("warn", "other GPUs", detail))
    info = gpu.info()
    link = f"up to gen {info['pcie_gen_max_system']} x{info['pcie_width_max']}, now x{info['pcie_width_now']}"
    slow = (info["pcie_gen_max_system"] or 0) < 4 or (info["pcie_width_now"] or 0) < 16
    note = (
        ": slower than gen 4 x16, offload results will show it" if slow else " (speed is judged under load)"
    )
    checks.append(Check("warn" if slow else "ok", "PCIe link", link + note))
    return checks


def check_numa(gpu, names: list[str]) -> list[Check]:
    node, why = telemetry.gpu_numa_node(gpu.bus_id())
    if node is None:
        return [Check("warn", "NUMA", f"runs without binding: {why}")]
    if shutil.which("numactl") is None:
        return [Check("FAIL", "NUMA", "numactl is not installed", "sudo apt install numactl")]
    checks = [Check("ok", "NUMA", f"the GPU is on node {node}")]
    offload = max(load.offload_gib for load in config.build_plan(names).loads) * capacity.GIB
    need = offload * PINNED_ROUNDING + HOST_OVERHEAD_BYTES
    memory = telemetry.node_memory(node)
    if memory:
        available = memory["free"] + memory["cache"]
        detail = f"{available / 1e9:.0f} GB available on node {node}, {need / 1e9:.0f} needed"
        good = available >= need
        fix = "" if good else f"numastat -m; ps aux --sort=-rss | head   (free memory on node {node})"
        checks.append(Check("ok" if good else "FAIL", "RAM", detail, fix))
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
    checks = [Check("ok" if "Ubuntu 22.04" in release else "warn", "system", release)]
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        checks.append(Check("FAIL", "platform", f"{platform.system()} {platform.machine()}",
                            "use the Linux x86_64 server"))  # fmt: skip
    if shutil.which("tmux") is None:
        checks.append(Check("warn", "tmux", "not installed; the run ends if your connection drops"))
    if gpu is not None:
        checks += check_gpu(gpu, server_power)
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
    if shutil.which("sudo") or os.geteuid() == 0:
        telemetry.ask_for_sudo()
    checks = run_checks(names, gpu)
    good = show(checks) and good
    if checks[-1].status == "ok":
        good = show([measure_refresh()]) and good
    missing = missing_checkpoints(names)
    if missing:
        size = sum(map(config.checkpoint_bytes, missing)) / 1e9
        print(f"\n{len(missing)} checkpoints ({size:.0f} GB) are not downloaded yet: ./bench download")
    failed = {c.name for c in checks if c.status == "FAIL"}
    if good:
        print("\nReady.")
    elif gpu is not None and failed <= {"server power", "other GPUs"}:
        print("\nReady, except for the server's power. Fix that line and run ./bench doctor again,")
        print("or measure without it: add --no-server-power to ./bench smoke and ./bench run.")
    else:
        print("\nFix the lines marked FAIL, then run ./bench doctor again.")
    return 0 if good else 1
