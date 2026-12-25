"""The plan, the capacity rule, the prompts, and the vLLM argument names."""

from pathlib import Path

import pytest

from a100_llm_microbench import capacity, config, engine
from a100_llm_microbench.config import Shape, UserError

ALL = ["memory", "control", "overflow", "smoke"]
VLLM_FIELDS = set((Path(__file__).parent / "vllm_0_34_0_engine_args.txt").read_text().split())


def test_campaign_matrix():
    plan = config.build_plan(config.suite_names(None))
    count = {s: sum(load.suite == s for load, _ in plan.cells) for s in ("memory", "control", "overflow")}
    assert count == {"memory": 63, "control": 8, "overflow": 4}
    assert [load.suite for load in plan.loads][-1] == "overflow"  # the riskiest comes last
    skipped = [s["cell"] for s in plan.skipped]
    assert sum("8b__fp32" in cell for cell in skipped) == 13  # 32 GB of weights, no shape fits
    assert [cell for cell in skipped if "8b__fp32" not in cell] == [
        "memory__llama-3.1-8b__fp16__32768x1",
        "memory__llama-3.1-8b__fp16__32768x128",
    ]


def test_every_cell_id_is_unique():
    cells = [load.cell_id(shape) for load, shape in config.build_plan(ALL).cells]
    assert len(cells) == len(set(cells))


@pytest.mark.parametrize("load", config.build_plan(ALL).loads, ids=lambda x: x.id)
def test_every_decode_cell_has_its_single_token_partner(load):
    for shape in map(Shape.parse, load.shapes):
        assert f"{shape.input_tokens}x1" in load.shapes


@pytest.mark.parametrize("load", config.build_plan(ALL).loads, ids=lambda x: x.id)
def test_kv_cache_holds_the_longest_request(load):
    """vLLM counts in blocks of 64 tokens and keeps one block for itself."""
    block = 64 * load.kv_bytes_per_token
    assert load.kv_cache_memory_bytes // block - 1 >= -(-load.max_model_len // 64)
    longest = max(sum(vars(Shape.parse(s)).values()) for s in load.shapes)
    assert load.max_model_len >= longest


def test_capacity_rule():
    gib = capacity.GIB
    assert capacity.why_too_big(5 * gib, 0, gib) is None
    assert capacity.why_too_big(70 * gib, 0, gib)
    assert capacity.why_too_big(70 * gib, 53, gib) is None


def test_kv_bytes_per_token_by_hand():
    by_id = {load.id: load for load in config.build_plan(ALL).loads}
    # layers x (key + value) x heads x head size x bytes
    assert by_id["memory__llama-3.2-1b__fp16"].kv_bytes_per_token == 16 * 2 * 8 * 64 * 2
    assert by_id["memory__llama-3.1-8b__fp16"].kv_bytes_per_token == 32 * 2 * 8 * 128 * 2


LOADS = [(x, False) for x in config.build_plan(ALL).loads]
LOADS += [(x, True) for x, _ in LOADS if x.prefetch_fallback]


@pytest.mark.parametrize(("load", "prefetch"), LOADS, ids=lambda x: getattr(x, "id", x))
def test_engine_arguments_exist_in_vllm(load, prefetch):
    args = engine.engine_args(load.to_dict(), "model", 1, prefetch)
    assert set(args) <= VLLM_FIELDS
    assert args["enable_prefix_caching"] is False
    assert args["max_num_seqs"] == 1
    assert args.get("offload_backend") == ("prefetch" if prefetch else "uva" if load.offload_gib else None)


def test_prompts_match_the_published_hashes():
    # From prompts/manifest of the CPU benchmark at commit 83e0455, so both runs read the same tokens.
    lengths = {Shape.parse(s).input_tokens for x in config.build_plan(ALL).loads for s in x.shapes}
    for length in lengths:
        assert len(config.prompt(length)) == length


def test_a_changed_prompt_is_refused(monkeypatch):
    stream = config._token_stream()
    monkeypatch.setattr(config, "_token_stream", lambda: {**stream, "ids": [1, *stream["ids"][1:]]})
    with pytest.raises(UserError, match="does not match"):
        config.prompt(128)


def test_unknown_suite():
    with pytest.raises(UserError, match="Unknown suite"):
        config.suite_names("nope")
