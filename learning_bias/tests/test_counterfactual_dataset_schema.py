from __future__ import annotations

from pathlib import Path
import sys

import jsonlines

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from dataset_artifacts import CounterfactualExample, read_examples_jsonl, write_examples_jsonl


def test_counterfactual_row_roundtrip(tmp_path):
    path = tmp_path / "examples.jsonl"
    row = CounterfactualExample(
        prompt_text="p",
        prompt_token_ids=[1, 2],
        prefix_text="pre",
        prefix_token_ids=[3],
        sampled_token_text="tok",
        sampled_token_id=42,
        suffix_text="suf",
        suffix_token_ids=[4, 5],
        corrected=True,
        length=2,
        reward=0.5,
    )
    write_examples_jsonl(path, [row])
    got = read_examples_jsonl(path)
    assert len(got) == 1
    assert got[0].sampled_token_id == 42
    assert got[0].corrected is True
    assert got[0].length == 2
    assert got[0].reward == 0.5
    assert got[0].prompt_text == "p"
    assert got[0].prompt_token_ids == [1, 2]
    assert got[0].prefix_text == "pre"
    assert got[0].prefix_token_ids == [3]
    assert got[0].sampled_token_text == "tok"
    assert got[0].suffix_text == "suf"
    assert got[0].suffix_token_ids == [4, 5]


def test_written_row_contains_canonical_and_compat_keys(tmp_path):
    path = tmp_path / "examples.jsonl"
    row = CounterfactualExample(
        prompt_text="prompt",
        prompt_token_ids=[10],
        prefix_text="prefix",
        prefix_token_ids=[11],
        sampled_token_text="token",
        sampled_token_id=12,
        suffix_text="suffix",
        suffix_token_ids=[13, 14],
        corrected=False,
        length=2,
        reward=0.25,
    )
    write_examples_jsonl(path, [row])
    with jsonlines.open(str(path), mode="r") as r:
        payload = next(iter(r))
    expected = {
        "prompt_text",
        "prompt_token_ids",
        "prefix_text",
        "prefix_token_ids",
        "sampled_token_text",
        "sampled_token_id",
        "suffix_text",
        "suffix_token_ids",
        "corrected",
        "correctness",
        "length",
        "reward",
        "reward_correctness_component",
        "reward_length_component",
    }
    assert expected.issubset(payload.keys())


def test_reader_accepts_legacy_correctness_alias(tmp_path):
    path = tmp_path / "examples.jsonl"
    with jsonlines.open(str(path), mode="w") as w:
        w.write(
            {
                "prompt_text": "p",
                "prompt_token_ids": [1],
                "prefix_text": "x",
                "prefix_token_ids": [2],
                "sampled_token_text": "y",
                "sampled_token_id": 3,
                "suffix_text": "z",
                "suffix_token_ids": [4],
                "correctness": True,
                "length": 1,
                "reward": 1.0,
            }
        )
    got = read_examples_jsonl(path)
    assert len(got) == 1
    assert got[0].corrected is True

