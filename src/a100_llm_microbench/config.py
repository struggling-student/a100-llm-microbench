"""Models, suites and prompts: reads the YAML files and expands them into loads and cells."""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import asdict, dataclass, field
from functools import cache
from pathlib import Path

import yaml

from . import capacity

ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = ROOT / "models"
KV_HEADROOM = 1.10
KV_SPARE_TOKENS = 256  # at least this much headroom: vLLM works in 64-token blocks and keeps one for itself
LENGTH_STEP = 128  # max_model_len is rounded up to a multiple of this


class UserError(Exception):
    """An expected problem. The message says what happened and what to type next; no traceback."""


@dataclass(frozen=True)
class Shape:
    input_tokens: int
    output_tokens: int

    def __str__(self) -> str:
        return f"{self.input_tokens}x{self.output_tokens}"

    @classmethod
    def parse(cls, text: str) -> Shape:
        left, right = text.split("x")
        return cls(int(left), int(right))


@dataclass
class Load:
    """One engine process: a model, a precision and an offload setting, with the shapes it runs."""

    id: str
    suite: str
    model: str
    precision: str
    checkpoint: str
    dtype: str
    enforce_eager: bool
    offload_gib: float
    protocol: dict
    kv_bytes_per_token: int
    weight_bytes: int
    read_bytes: int
    layers: int
    shapes: list[str] = field(default_factory=list)
    max_model_len: int = 0
    kv_cache_memory_bytes: int = 0
    idle_with_engine: bool = False
    prefetch_fallback: dict | None = None

    def cell_id(self, shape: str) -> str:
        return f"{self.id}__{shape}"

    @property
    def cells(self) -> list[str]:
        return [self.cell_id(s) for s in self.shapes]

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class Plan:
    suites: list[str]
    loads: list[Load]
    skipped: list[dict]

    @property
    def cells(self) -> list[tuple[Load, str]]:
        return [(load, shape) for load in self.loads for shape in load.shapes]

    def to_dict(self) -> dict:
        return {"suites": self.suites, "loads": [x.to_dict() for x in self.loads], "skipped": self.skipped}

    @classmethod
    def from_dict(cls, data: dict) -> Plan:
        return cls(data["suites"], [Load(**x) for x in data["loads"]], data["skipped"])


def write_json(path: Path, data: dict) -> None:
    """Replace the file in one step, so a crash never leaves half a file."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    os.replace(temporary, path)


def _read(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text())


@cache
def models() -> dict:
    return _read("models.yaml")


@cache
def suites() -> dict:
    return _read("suites.yaml")


def suite_names(choice: str | None) -> list[str]:
    known = list(suites()["suites"])
    if choice in (None, "all"):
        return list(suites()["campaign"])
    names = choice.split(",")
    for name in names:
        if name not in known:
            raise UserError(f"Unknown suite '{name}'. Use one of: {', '.join([*known, 'all'])}.")
    return names


def context_length(shapes: list[str]) -> int:
    longest = max(sum(asdict(Shape.parse(s)).values()) for s in shapes)
    return -(-longest // LENGTH_STEP) * LENGTH_STEP


def kv_cache_bytes(kv_bytes_per_token: int, max_model_len: int) -> int:
    return int(kv_bytes_per_token * max(max_model_len * KV_HEADROOM, max_model_len + KV_SPARE_TOKENS))


def build_plan(names: list[str], protocol_override: dict | None = None) -> Plan:
    """Expand suites into loads. A cell that cannot fit in GPU memory is skipped with its reason."""
    loads: list[Load] = []
    skipped: list[dict] = []
    for name in names:
        suite = suites()["suites"][name]
        protocol = {**suites()["protocol"], **suite.get("protocol", {}), **(protocol_override or {})}
        idle = suite.get("idle_with_engine")
        for entry in suite["loads"]:
            model = models()["models"][entry["model"]]
            offloads = entry.get("offload_gib", [0])
            for precision in entry["precisions"]:
                spec = model["precisions"][precision]
                kv = capacity.kv_bytes_per_token(model, spec)
                for gib in offloads:
                    load_id = f"{name}__{entry['model']}__{precision}"
                    if gib or len(offloads) > 1:
                        load_id += f"__offload{gib}"
                    load = Load(
                        id=load_id,
                        suite=name,
                        model=entry["model"],
                        precision=precision,
                        checkpoint=spec["checkpoint"],
                        dtype=spec["dtype"],
                        enforce_eager=entry.get("enforce_eager", suite["enforce_eager"]),
                        offload_gib=gib,
                        protocol=protocol,
                        kv_bytes_per_token=kv,
                        weight_bytes=spec["weight_bytes"],
                        read_bytes=spec["read_bytes"],
                        layers=model["layers"],
                        idle_with_engine=idle == {"model": entry["model"], "precision": precision},
                        prefetch_fallback=entry.get("prefetch_fallback"),
                    )
                    for shape in suite["shapes"]:
                        kv_bytes = kv_cache_bytes(kv, context_length([shape]))
                        reason = capacity.why_too_big(spec["weight_bytes"], gib, kv_bytes)
                        if reason:
                            skipped.append({"cell": load.cell_id(shape), "reason": reason})
                        else:
                            load.shapes.append(shape)
                    if load.shapes:
                        load.max_model_len = context_length(load.shapes)
                        load.kv_cache_memory_bytes = kv_cache_bytes(kv, load.max_model_len)
                        loads.append(load)
    return Plan(names, loads, skipped)


def checkpoint_dir(key: str) -> Path:
    spec = models()["checkpoints"][key]
    return MODELS_DIR / f"{spec['repo'].split('/')[1]}@{spec['revision'][:12]}"


def checkpoints_for(names: list[str]) -> list[str]:
    return list(dict.fromkeys(load.checkpoint for load in build_plan(names).loads))


def checkpoint_bytes(key: str) -> int:
    return sum(size for size, _ in models()["checkpoints"][key]["files"].values())


def prompt_sha256(ids: list[int]) -> str:
    return hashlib.sha256(struct.pack(f"<{len(ids)}I", *ids)).hexdigest()


@cache
def _token_stream() -> dict:
    return json.loads((ROOT / "data" / "natural-v1.json").read_text())


def prompt(length: int) -> list[int]:
    """The first `length` IDs of the CPU benchmark's stream, checked against its published hash."""
    stream = _token_stream()
    ids = stream["ids"][:length]
    expected = stream["lengths"].get(str(length))
    if expected is None or prompt_sha256(ids) != expected:
        raise UserError(f"Prompt of {length} tokens does not match its hash. Run: git checkout data/")
    return ids
