from __future__ import annotations

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(__file__))

try:
    from dataset_artifacts import CounterfactualExample
    from learn_deltas import _validate_and_filter_examples_for_required_prompts
except ImportError:  # pragma: no cover - support package-style test invocation.
    from delta.dataset_artifacts import CounterfactualExample
    from delta.learn_deltas import _validate_and_filter_examples_for_required_prompts


def _example(prompt_text: str, tok: int) -> CounterfactualExample:
    return CounterfactualExample(
        prompt_text=prompt_text,
        prompt_token_ids=[1, 2],
        prefix_text="prefix",
        prefix_token_ids=[1],
        sampled_token_text="tok",
        sampled_token_id=tok,
        suffix_text="suffix",
        suffix_token_ids=[2],
        corrected=True,
        length=1,
        reward=1.0,
    )


class TestDatasetCoverageFilter(unittest.TestCase):
    def test_validate_filter_keeps_only_required_prompts(self) -> None:
        examples = [
            _example("prompt-a", 1),
            _example("prompt-a", 2),
            _example("prompt-b", 3),
            _example("prompt-extra", 4),
        ]
        required = {
            "prompt-a": [0],
            "prompt-b": [1],
        }

        filtered = _validate_and_filter_examples_for_required_prompts(examples, required)

        self.assertEqual(len(filtered), 3)
        self.assertTrue(all(ex.prompt_text in {"prompt-a", "prompt-b"} for ex in filtered))

    def test_validate_filter_raises_when_required_prompt_missing(self) -> None:
        examples = [
            _example("prompt-a", 1),
            _example("prompt-extra", 2),
        ]
        required = {
            "prompt-a": [0],
            "prompt-missing": [1743],
        }

        with self.assertRaises(ValueError) as exc_ctx:
            _validate_and_filter_examples_for_required_prompts(examples, required)

        msg = str(exc_ctx.exception)
        self.assertIn("Mismatch between SPLIT_YAML_PATH train subset", msg)
        self.assertIn("missing from dataset rows", msg)
        self.assertIn("idx=1743", msg)

    def test_validate_filter_no_required_prompts_returns_input(self) -> None:
        examples = [_example("prompt-a", 1)]
        filtered = _validate_and_filter_examples_for_required_prompts(examples, {})
        self.assertEqual(filtered, examples)


if __name__ == "__main__":
    unittest.main()

