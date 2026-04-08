"""Helpers to reuse lm-eval's built-in AIME prompt/generation settings."""

from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import yaml
from jinja2 import Template
from yaml.nodes import MappingNode, ScalarNode, SequenceNode

_AIME_TASK_YAMLS = {
    "aime": "aime.yaml",
    "aime24": "aime24.yaml",
    "aime25": "aime25.yaml",
}


class _TaskYamlLoader(yaml.SafeLoader):
    pass


def _unknown_tag(loader: _TaskYamlLoader, tag_suffix: str, node):
    # lm_eval task YAMLs use custom tags like !function. For our adapter we only
    # need plain fields (doc_to_text / generation_kwargs / doc_to_target), so
    # deserialize unknown tags to ordinary Python values.
    if isinstance(node, ScalarNode):
        return loader.construct_scalar(node)
    if isinstance(node, SequenceNode):
        return loader.construct_sequence(node)
    if isinstance(node, MappingNode):
        return loader.construct_mapping(node)
    return None


_TaskYamlLoader.add_multi_constructor("!", _unknown_tag)


def _aime_tasks_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[2]
    return repo_root / "lm_eval" / "tasks" / "aime"


@lru_cache(maxsize=None)
def _load_task_cfg(variant: str) -> dict:
    if variant not in _AIME_TASK_YAMLS:
        raise ValueError(f"Unsupported AIME variant: {variant!r}")
    cfg_path = _aime_tasks_dir() / _AIME_TASK_YAMLS[variant]
    with open(cfg_path) as f:
        raw = yaml.load(f, Loader=_TaskYamlLoader)
    if not isinstance(raw, dict):
        raise ValueError(f"Invalid AIME task yaml at {cfg_path}")
    return raw


def get_aime_stop_strings(problem: dict) -> list[str]:
    variant = str(problem.get("aime_variant", "aime"))
    cfg = _load_task_cfg(variant)
    generation_kwargs = cfg.get("generation_kwargs", {})
    until = generation_kwargs.get("until", [])
    if isinstance(until, list):
        return [str(x) for x in until]
    if isinstance(until, str):
        return [until]
    return ["Question:"]


def get_aime_answer_key(problem: dict) -> str:
    variant = str(problem.get("aime_variant", "aime"))
    cfg = _load_task_cfg(variant)
    doc_to_target = str(cfg.get("doc_to_target", "{{Answer}}"))
    m = re.search(r"\{\{\s*([^}\s]+)\s*\}\}", doc_to_target)
    return m.group(1) if m else "Answer"


def render_aime_prompt(problem: dict) -> str:
    variant = str(problem.get("aime_variant", "aime"))
    cfg = _load_task_cfg(variant)
    tmpl = str(cfg.get("doc_to_text", "Question: {{Question}}\\nAnswer:"))
    doc = problem.get("aime_doc")
    if not isinstance(doc, dict):
        # Fallback when legacy records do not include raw dataset doc.
        question_key = str(problem.get("aime_question_key", "Question"))
        doc = {question_key: problem.get("problem", "")}
    return Template(tmpl).render(**doc)
