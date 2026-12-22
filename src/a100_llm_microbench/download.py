"""Fetches the pinned checkpoints and proves every weight file with its SHA-256."""

from __future__ import annotations

import hashlib
import os
import shutil
import signal
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import config
from .config import UserError

MARKER = ".verified"
EXTRA_FILES = ["*.json", "LICENSE*", "USE_POLICY*", "README.md"]


def is_complete(key: str) -> bool:
    folder = config.checkpoint_dir(key)
    files = config.models()["checkpoints"][key]["files"]
    sizes_match = all(
        (folder / name).exists() and (folder / name).stat().st_size == size
        for name, (size, _) in files.items()
    )
    return sizes_match and (folder / MARKER).exists()


def _sha256(path: Path) -> str:
    with open(path, "rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def verify(key: str) -> None:
    folder = config.checkpoint_dir(key)
    files = config.models()["checkpoints"][key]["files"]
    with ThreadPoolExecutor(4) as pool:
        found = dict(zip(files, pool.map(lambda name: _sha256(folder / name), files), strict=True))
    for name, (_, expected) in files.items():
        if found[name] != expected:
            (folder / name).unlink()
            raise UserError(
                f"{name} was damaged in transit and has been removed. Run ./bench download again."
            )
    (folder / MARKER).write_text("".join(f"{found[name]}  {name}\n" for name in files))


def _stop_at_once(again: str) -> None:
    """On Ctrl-C the library would first finish the current file, which can take many minutes."""

    def stop(signum, frame) -> None:
        print(f"\nStopped. Finished files are kept. Continue with: {again}", flush=True)
        os._exit(130)

    signal.signal(signal.SIGINT, stop)


def download(names: list[str]) -> int:
    again = "./bench download"
    if names != config.suite_names(None):
        again += f" --suite {','.join(names)}"
    keys = config.checkpoints_for(names)
    todo = [key for key in keys if not is_complete(key)]
    for key in keys:
        if key not in todo:
            print(f"  have  {key}")
    need = sum(config.checkpoint_bytes(key) for key in todo)
    free = shutil.disk_usage(config.ROOT).free
    if need > free:
        raise UserError(f"{need / 1e9:.0f} GB to download but {free / 1e9:.0f} GB free. Check: df -h .")
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import HfHubHTTPError
    from huggingface_hub.utils import logging

    logging.set_verbosity_error()  # it would recommend a token, which is not needed
    _stop_at_once(again)
    for key in todo:
        spec = config.models()["checkpoints"][key]
        size = config.checkpoint_bytes(key) / 1e9
        print(f"  get   {key}  {size:.1f} GB from {spec['repo']}", flush=True)
        for left_over in config.checkpoint_dir(key).glob(".cache/**/*.incomplete"):
            left_over.unlink()  # a file that was cut off starts again, so its old part only takes space
        try:
            snapshot_download(
                spec["repo"],
                revision=spec["revision"],
                local_dir=config.checkpoint_dir(key),
                allow_patterns=[*spec["files"], *EXTRA_FILES],
                token=False,  # every repository is public; never send a token
            )
        except (HfHubHTTPError, OSError) as exc:
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            raise UserError(
                f"Download of {spec['repo']} stopped: {reason}\n"
                f"Finished files are kept. Continue with: {again}"
            ) from exc
        print("        checking SHA-256", flush=True)
        verify(key)
    print(f"All checkpoints are in {config.MODELS_DIR.name}/ and match their SHA-256.")
    return 0
