"""Index parsing and subset selection for benchmark datasets."""

from __future__ import annotations

import logging
import random
import re
from pathlib import Path

import jsonlines
import pandas as pd
import yaml

log = logging.getLogger(__name__)


def load_dataset(*args, **kwargs):
    """Lazy-load Hugging Face datasets only on dataset fetch paths."""
    from datasets import load_dataset as _hf_load_dataset

    return _hf_load_dataset(*args, **kwargs)


def parse_index_string(s: str) -> list[int]:
    """Parse a comma-separated string of 0-based indices.

    Validates: non-negative, no duplicates, no malformed tokens.
    """
    if not s or not s.strip():
        raise ValueError("Index string is empty.")

    indices: list[int] = []
    seen: set[int] = set()
    for token in s.split(","):
        token = token.strip()
        if not token:
            continue
        try:
            idx = int(token)
        except ValueError:
            raise ValueError(f"Malformed index token: {token!r}")
        if idx < 0:
            raise ValueError(f"Negative index not allowed: {idx}")
        if idx in seen:
            raise ValueError(f"Duplicate index: {idx}")
        seen.add(idx)
        indices.append(idx)

    if not indices:
        raise ValueError("No valid indices found in string.")
    return indices


def load_manifest(manifest_path: str | Path) -> pd.DataFrame:
    """Load a JSONL manifest into a DataFrame."""
    records = []
    with jsonlines.open(str(manifest_path)) as reader:
        for obj in reader:
            records.append(obj)
    return pd.DataFrame(records)


def load_subset(
    manifest_path: str | Path, indices: list[int]
) -> pd.DataFrame:
    """Select rows from a manifest by 0-based indices."""
    df = load_manifest(manifest_path)
    max_idx = len(df) - 1
    for idx in indices:
        if idx > max_idx:
            raise ValueError(
                f"Index {idx} out of range [0, {max_idx}] "
                f"(manifest has {len(df)} records)."
            )
    return df.loc[df["index"].isin(indices)].reset_index(drop=True)


HENDRYCKS_MATH_SUBJECTS = [
    "algebra",
    "counting_and_probability",
    "geometry",
    "intermediate_algebra",
    "number_theory",
    "prealgebra",
    "precalculus",
]

GPQA_VARIANTS = ["gpqa_main", "gpqa_extended", "gpqa_diamond"]
HUMANEVAL_BENCHMARKS = {"humaneval", "humaneval_instruct", "humaneval_64"}
MATH_BENCHMARKS = {"minerva_math", "hendrycks_math"}
_SPLIT_SUBSET_KEYS = {"cluster", "train", "valid", "test"}
_SPLIT_METADATA_KEYS = {
    "benchmark",
    "variants",
    "gpqa_variants",
    "aime_variants",
    "task",
    "dataset",
}

AIME_VARIANT_SPECS = {
    "aime": {
        "dataset_path": "gneubig/aime-1983-2024",
        "default_split": "train",
        "question_key": "Question",
        "answer_key": "Answer",
    },
    "aime24": {
        "dataset_path": "Maxwell-Jia/AIME_2024",
        "default_split": "train",
        "question_key": "Problem",
        "answer_key": "Answer",
    },
    "aime25": {
        "dataset_path": "math-ai/aime25",
        "default_split": "test",
        "question_key": "problem",
        "answer_key": "answer",
    },
}
AIME_VARIANTS = list(AIME_VARIANT_SPECS.keys())

# Map dataset subject name to lm_eval task name by benchmark family.
SUBJECT_TO_LMEVAL_TASK: dict[str, dict[str, str]] = {
    "minerva_math": {
        "algebra": "minerva_math_algebra",
        "counting_and_probability": "minerva_math_counting_and_prob",
        "geometry": "minerva_math_geometry",
        "intermediate_algebra": "minerva_math_intermediate_algebra",
        "number_theory": "minerva_math_num_theory",
        "prealgebra": "minerva_math_prealgebra",
        "precalculus": "minerva_math_precalc",
    },
    "hendrycks_math": {
        "algebra": "hendrycks_math_algebra",
        "counting_and_probability": "hendrycks_math_counting_and_prob",
        "geometry": "hendrycks_math_geometry",
        "intermediate_algebra": "hendrycks_math_intermediate_algebra",
        "number_theory": "hendrycks_math_num_theory",
        "prealgebra": "hendrycks_math_prealgebra",
        "precalculus": "hendrycks_math_precalc",
    },
}


def build_lmeval_samples(
    global_indices: list[int],
    split: str = "test",
    benchmark: str = "minerva_math",
    gpqa_variants: list[str] | None = None,
    aime_variants: list[str] | None = None,
    gpqa_setting: str = "zeroshot",
) -> dict[str, list[int]]:
    """Map global indices (our convention) to lm_eval samples dict.

    Returns dict like {"minerva_math_algebra": [0, 3], "minerva_math_geometry": [1], ...}
    for use with lm_eval simple_evaluate(samples=...).
    """
    per_task: dict[str, list[int]] = {}
    global_idx = 0
    global_indices_set = set(global_indices)

    if benchmark in MATH_BENCHMARKS:
        subject_task_map = SUBJECT_TO_LMEVAL_TASK[benchmark]
        for subj in HENDRYCKS_MATH_SUBJECTS:
            ds = load_dataset("EleutherAI/hendrycks_math", name=subj, split=split)
            task_name = subject_task_map[subj]
            local_indices: list[int] = []
            for local_idx, _ in enumerate(ds):
                if global_idx in global_indices_set:
                    local_indices.append(local_idx)
                global_idx += 1
            if local_indices:
                per_task[task_name] = local_indices
    elif benchmark == "gpqa":
        variants = gpqa_variants or list(GPQA_VARIANTS)
        for variant in variants:
            ds = load_dataset("Idavidrein/gpqa", name=variant, split=split)
            task_name = f"{variant}_{gpqa_setting}"
            local_indices: list[int] = []
            for local_idx, _ in enumerate(ds):
                if global_idx in global_indices_set:
                    local_indices.append(local_idx)
                global_idx += 1
            if local_indices:
                per_task[task_name] = local_indices
    elif benchmark == "aime":
        variants = aime_variants or list(AIME_VARIANTS)
        for variant in variants:
            spec = AIME_VARIANT_SPECS[variant]
            hf_split = _resolve_aime_split(split, variant)
            ds = load_dataset(spec["dataset_path"], split=hf_split)
            local_indices: list[int] = []
            for local_idx, _ in enumerate(ds):
                if global_idx in global_indices_set:
                    local_indices.append(local_idx)
                global_idx += 1
            if local_indices:
                per_task[variant] = local_indices
    elif benchmark in HUMANEVAL_BENCHMARKS:
        hf_split = _resolve_humaneval_split(split)
        ds = load_dataset("openai/openai_humaneval", split=hf_split)
        local_indices: list[int] = []
        for local_idx, _ in enumerate(ds):
            if global_idx in global_indices_set:
                local_indices.append(local_idx)
            global_idx += 1
        if local_indices:
            per_task[benchmark] = local_indices
    else:
        raise ValueError(f"Unsupported benchmark: {benchmark!r}")

    return per_task


def load_problems(
    task: str = "minerva_math",
    split: str = "test",
    indices: list[int] | None = None,
    gpqa_variants: list[str] | None = None,
    aime_variants: list[str] | None = None,
) -> list[dict]:
    """Load benchmark problems, optionally filtered to specific indices.

    Returns a list of dicts with keys: index, problem, solution, subject, level.
    """
    if task in MATH_BENCHMARKS:
        all_problems = _load_all_problems_for_split(task, split)
    elif task == "gsm8k":
        all_problems = _load_all_problems_for_split("gsm8k", split)
    elif task == "gpqa":
        variants = gpqa_variants or list(GPQA_VARIANTS)
        all_problems = _load_all_gpqa_for_split(split, variants)
    elif task == "aime":
        variants = aime_variants or list(AIME_VARIANTS)
        all_problems = _load_all_aime_for_split(split, variants)
    elif task == "ifeval":
        all_problems = _load_all_problems_for_split("ifeval", split)
    elif task in HUMANEVAL_BENCHMARKS:
        all_problems = _load_all_problems_for_split(task, split)
    else:
        raise ValueError(f"Unsupported task: {task!r}")

    if indices is not None:
        max_idx = len(all_problems) - 1
        for idx in indices:
            if idx > max_idx:
                raise ValueError(
                    f"Index {idx} out of range [0, {max_idx}] "
                    f"(dataset has {len(all_problems)} problems)."
                )
        all_problems = [all_problems[i] for i in indices]

    return all_problems


# ---------------------------------------------------------------------------
# YAML-based split definitions
# ---------------------------------------------------------------------------


def _parse_entry(entry: str) -> list[tuple[str, str | None, int]]:
    """Parse a single YAML entry.

    Supported forms:
      - "<hf_split>:<index_or_range>" (Minerva-compatible)
      - "<hf_split>:<variant>:<index_or_range>" (GPQA)

    Returns list of (hf_split, variant_or_none, global_index) tuples.
    """
    if ":" not in entry:
        raise ValueError(f"Split entry must contain ':', got: {entry!r}")
    parts = [p.strip() for p in entry.split(":")]
    if len(parts) == 2:
        hf_split, spec = parts
        variant = None
    elif len(parts) == 3:
        hf_split, variant, spec = parts
    else:
        raise ValueError(
            f"Split entry must be '<split>:<idx>' or '<split>:<variant>:<idx>', got: {entry!r}"
        )
    if not hf_split:
        raise ValueError(f"Empty HF split name in entry: {entry!r}")

    if "-" in spec:
        parts = spec.split("-", 1)
        start, end = int(parts[0].strip()), int(parts[1].strip())
        if start < 0 or end < start:
            raise ValueError(f"Invalid range {start}-{end} in entry: {entry!r}")
        return [(hf_split, variant, i) for i in range(start, end + 1)]
    else:
        idx = int(spec)
        if idx < 0:
            raise ValueError(f"Negative index in entry: {entry!r}")
        return [(hf_split, variant, idx)]


def parse_split_yaml(path: str | Path) -> dict[str, list[tuple[str, str | None, int]]]:
    """Parse a YAML file defining train/valid/test subsets.

    Expected format::

        train:
          - train:0-7499
        valid:
          - test:0-2499
        test:
          - test:2500-4999

    Returns
    ``{"train": [("train", None, 0), ...], "valid": [...], "test": [...]}``.
    """
    raw = _read_split_yaml(path)

    result: dict[str, list[tuple[str, str | None, int]]] = {}
    for subset_name, entries in raw.items():
        if subset_name in _SPLIT_METADATA_KEYS:
            continue
        if subset_name not in _SPLIT_SUBSET_KEYS:
            # Preserve forward compatibility for custom subset names.
            log.warning(
                "Unknown subset key '%s' in split YAML; parsing as a subset list.",
                subset_name,
            )
        if entries is None:
            result[subset_name] = []
            continue
        if not isinstance(entries, list):
            raise ValueError(
                f"Expected list for subset '{subset_name}' in {path}, "
                f"got {type(entries).__name__}"
            )
        pairs: list[tuple[str, str | None, int]] = []
        for entry in entries:
            pairs.extend(_parse_entry(str(entry)))
        result[subset_name] = pairs

    return result


def load_problems_from_yaml(
    yaml_path: str | Path,
    subset: str,
) -> list[dict]:
    """Load benchmark problems for a named subset defined in split YAML.

    Each problem dict has keys: index, problem, solution, subject, level, hf_split.
    The ``index`` field is the global index within the HF split.
    """
    splits = parse_split_yaml(yaml_path)
    if subset not in splits:
        raise ValueError(
            f"Subset '{subset}' not found in {yaml_path}. "
            f"Available: {list(splits.keys())}"
        )

    entries = splits[subset]
    if not entries:
        return []

    raw = _read_split_yaml(yaml_path)
    benchmark = _parse_benchmark(raw)
    default_variants = _parse_gpqa_variants(raw)
    default_aime_variants = _parse_aime_variants(raw)

    needed_splits: dict[tuple[str, str | None], set[int]] = {}
    for hf_split, variant, idx in entries:
        if benchmark == "gpqa" and variant is None:
            if len(default_variants) != 1:
                raise ValueError(
                    "GPQA split YAML entries must include variant "
                    "('<split>:<variant>:<index>') or set exactly one default variant."
                )
            variant = default_variants[0]
        if benchmark == "aime" and variant is None:
            if len(default_aime_variants) != 1:
                raise ValueError(
                    "AIME split YAML entries must include variant "
                    "('<split>:<variant>:<index>') or set exactly one default AIME variant."
                )
            variant = default_aime_variants[0]
        needed_splits.setdefault((hf_split, variant), set()).add(idx)

    # Load each required HF split once and build a lookup
    split_data: dict[tuple[str, str | None], list[dict]] = {}
    for hf_split, variant in needed_splits:
        key = (hf_split, variant)
        if key not in split_data:
            split_data[key] = _load_all_problems_for_split(
                benchmark, hf_split, gpqa_variant=variant
            )

    problems: list[dict] = []
    for hf_split, variant, idx in entries:
        if benchmark == "gpqa" and variant is None:
            variant = default_variants[0]
        if benchmark == "aime" and variant is None:
            variant = default_aime_variants[0]
        all_probs = split_data[(hf_split, variant)]
        if idx >= len(all_probs):
            raise ValueError(
                f"Index {idx} out of range for split '{hf_split}' "
                f"(has {len(all_probs)} problems)."
            )
        prob = all_probs[idx].copy()
        prob["hf_split"] = hf_split
        prob["benchmark"] = benchmark
        if variant is not None:
            if benchmark == "gpqa":
                prob["gpqa_variant"] = variant
            if benchmark == "aime":
                prob["aime_variant"] = variant
        problems.append(prob)

    log.info(f"Loaded {len(problems)} problems for subset '{subset}' from {yaml_path}")
    return problems


def _load_all_problems_for_split(
    benchmark: str,
    hf_split: str,
    gpqa_variant: str | None = None,
) -> list[dict]:
    """Load all problems for a benchmark split, in global-index order."""
    if benchmark in MATH_BENCHMARKS:
        return _load_all_math_for_split(hf_split, benchmark=benchmark)
    if benchmark == "gsm8k":
        return _load_all_gsm8k_for_split(hf_split)
    if benchmark == "gpqa":
        if gpqa_variant is None:
            raise ValueError("gpqa_variant is required when benchmark='gpqa'")
        return _load_all_gpqa_variant_for_split(hf_split, gpqa_variant)
    if benchmark == "aime":
        if gpqa_variant is None:
            raise ValueError("aime_variant is required when benchmark='aime'")
        return _load_all_aime_variant_for_split(hf_split, gpqa_variant)
    if benchmark == "ifeval":
        return _load_all_ifeval_for_split(hf_split)
    if benchmark in HUMANEVAL_BENCHMARKS:
        return _load_all_humaneval_for_split(hf_split, benchmark=benchmark)
    raise ValueError(f"Unsupported benchmark: {benchmark!r}")


def _load_all_math_for_split(hf_split: str, benchmark: str) -> list[dict]:
    """Load all Hendrycks/Minerva math-family problems for a single HF split."""
    all_problems: list[dict] = []
    global_idx = 0
    for subj in HENDRYCKS_MATH_SUBJECTS:
        ds = load_dataset("EleutherAI/hendrycks_math", name=subj, split=hf_split)
        for row in ds:
            all_problems.append(
                {
                    "index": global_idx,
                    "problem": row["problem"],
                    "solution": row["solution"],
                    "subject": subj,
                    "level": row.get("level", ""),
                    "benchmark": benchmark,
                }
            )
            global_idx += 1
    return all_problems


def _load_all_gsm8k_for_split(hf_split: str) -> list[dict]:
    """Load GSM8K problems for a single HF split."""
    ds = load_dataset("openai/gsm8k", name="main", split=hf_split)
    all_problems: list[dict] = []
    for global_idx, row in enumerate(ds):
        all_problems.append(
            {
                "index": global_idx,
                "problem": row["question"],
                "solution": row["answer"],
                "subject": "gsm8k",
                "level": "",
                "benchmark": "gsm8k",
            }
        )
    return all_problems


def _load_all_ifeval_for_split(hf_split: str) -> list[dict]:
    """Load IFEval problems for a single HF split."""
    if hf_split != "train":
        log.warning(
            "IFEval dataset exposes only HF split 'train'; requested '%s', using 'train'.",
            hf_split,
        )
    ds = load_dataset("google/IFEval", split="train")
    all_problems: list[dict] = []
    for global_idx, row in enumerate(ds):
        all_problems.append(
            {
                "index": global_idx,
                "problem": row["prompt"],
                "solution": "",
                "subject": "ifeval",
                "level": "",
                "benchmark": "ifeval",
                "key": row["key"],
                "instruction_id_list": row["instruction_id_list"],
                "kwargs": row["kwargs"],
            }
        )
    return all_problems


def _load_all_humaneval_for_split(hf_split: str, benchmark: str) -> list[dict]:
    """Load HumanEval problems for a single HF split."""
    split = _resolve_humaneval_split(hf_split)
    ds = load_dataset("openai/openai_humaneval", split=split)
    all_problems: list[dict] = []
    for global_idx, row in enumerate(ds):
        entry_point = str(row["entry_point"])
        test_src = str(row["test"])
        prompt = str(row["prompt"])
        all_problems.append(
            {
                "index": global_idx,
                "problem": prompt,
                "solution": f"{test_src}\ncheck({entry_point})",
                "subject": "humaneval",
                "level": "",
                "benchmark": benchmark,
                "task_id": row.get("task_id"),
                "entry_point": entry_point,
                "prompt": prompt,
                "test": test_src,
            }
        )
    return all_problems


def _load_all_gpqa_for_split(hf_split: str, variants: list[str]) -> list[dict]:
    """Load all GPQA variants for one split and concatenate in variant order."""
    all_problems: list[dict] = []
    for variant in variants:
        all_problems.extend(_load_all_gpqa_variant_for_split(hf_split, variant))
    # Reindex globally across selected variants.
    for i, p in enumerate(all_problems):
        p["index"] = i
    return all_problems


def _load_all_aime_for_split(hf_split: str, variants: list[str]) -> list[dict]:
    """Load all AIME variants for one split and concatenate in variant order."""
    all_problems: list[dict] = []
    for variant in variants:
        all_problems.extend(_load_all_aime_variant_for_split(hf_split, variant))
    # Reindex globally across selected variants.
    for i, p in enumerate(all_problems):
        p["index"] = i
    return all_problems


def _load_all_aime_variant_for_split(hf_split: str, variant: str) -> list[dict]:
    """Load an AIME variant split and normalize to the shared problem schema."""
    if variant not in AIME_VARIANTS:
        raise ValueError(f"Unsupported AIME variant: {variant!r}")
    spec = AIME_VARIANT_SPECS[variant]
    split = _resolve_aime_split(hf_split, variant)
    ds = load_dataset(spec["dataset_path"], split=split)

    all_problems: list[dict] = []
    for global_idx, row in enumerate(ds):
        all_problems.append(
            _normalize_aime_row(
                row,
                global_idx=global_idx,
                variant=variant,
                question_key=spec["question_key"],
                answer_key=spec["answer_key"],
            )
        )
    return all_problems


def _load_all_gpqa_variant_for_split(hf_split: str, variant: str) -> list[dict]:
    """Load a GPQA variant split and normalize to the shared problem schema."""
    split = _resolve_gpqa_split(hf_split)
    try:
        ds = load_dataset("Idavidrein/gpqa", name=variant, split=split)
    except Exception as e:
        raise RuntimeError(
            "Failed to load GPQA dataset (Idavidrein/gpqa). "
            "GPQA is gated; accept HF terms and run 'huggingface-cli login'."
        ) from e
    all_problems: list[dict] = []
    variant_offset = GPQA_VARIANTS.index(variant) if variant in GPQA_VARIANTS else 0
    for global_idx, row in enumerate(ds):
        all_problems.append(
            _normalize_gpqa_row(
                row,
                global_idx=global_idx,
                variant=variant,
                seed=42 + (variant_offset * 1_000_000) + global_idx,
            )
        )
    return all_problems


def _resolve_gpqa_split(split: str) -> str:
    if split != "train":
        log.warning(
            "GPQA dataset exposes only HF split 'train'; requested '%s', using 'train'.",
            split,
        )
    return "train"


def _resolve_aime_split(split: str, variant: str) -> str:
    spec = AIME_VARIANT_SPECS[variant]
    default_split = spec["default_split"]
    if split != default_split:
        log.warning(
            "AIME variant '%s' uses HF split '%s'; requested '%s', using '%s'.",
            variant,
            default_split,
            split,
            default_split,
        )
    return default_split


def _resolve_humaneval_split(split: str) -> str:
    if split != "test":
        log.warning(
            "HumanEval dataset exposes only HF split 'test'; requested '%s', using 'test'.",
            split,
        )
    return "test"


def _preprocess_gpqa_text(text: str | None) -> str:
    if text is None:
        return " "
    out = text.strip()
    out = out.replace(" [title]", ". ")
    out = re.sub(r"\[.*?\]", "", out)
    out = out.replace("  ", " ")
    return out


def _normalize_gpqa_row(row: dict, global_idx: int, variant: str, seed: int) -> dict:
    """Normalize one GPQA record to the internal problem schema.

    We use deterministic shuffling so YAML index selections are stable.
    """
    question = _preprocess_gpqa_text(row.get("Question"))
    choices = [
        _preprocess_gpqa_text(row.get("Incorrect Answer 1")),
        _preprocess_gpqa_text(row.get("Incorrect Answer 2")),
        _preprocess_gpqa_text(row.get("Incorrect Answer 3")),
        _preprocess_gpqa_text(row.get("Correct Answer")),
    ]
    rng = random.Random(seed)
    rng.shuffle(choices)
    correct_answer = _preprocess_gpqa_text(row.get("Correct Answer"))
    correct_idx = choices.index(correct_answer)
    answer_label = f"({chr(65 + correct_idx)})"

    # Match lm-eval gpqa generative doc_to_text format.
    prompt = (
        f"Question: {question}\nChoices:\n"
        f"(A) {choices[0]}\n"
        f"(B) {choices[1]}\n"
        f"(C) {choices[2]}\n"
        f"(D) {choices[3]}\n"
        "Answer:"
    )
    return {
        "index": global_idx,
        "problem": prompt,
        "solution": answer_label,
        "subject": variant,
        "level": "",
        "benchmark": "gpqa",
        "gpqa_variant": variant,
        "choices": choices,
        "question": question,
    }


def _normalize_aime_row(
    row: dict,
    global_idx: int,
    variant: str,
    question_key: str,
    answer_key: str,
) -> dict:
    """Normalize one AIME record to the internal problem schema."""
    question = str(row.get(question_key, "")).strip()
    answer = str(row.get(answer_key, "")).strip()
    return {
        "index": global_idx,
        "problem": question,
        "solution": answer,
        "subject": variant,
        "level": "",
        "benchmark": "aime",
        "aime_variant": variant,
        "aime_answer_key": answer_key,
        "aime_question_key": question_key,
        "aime_doc": dict(row),
    }


def _read_split_yaml(path: str | Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Split YAML not found: {path}")
    with open(path) as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Expected top-level dict in {path}, got {type(raw).__name__}")
    return raw


def _parse_benchmark(raw: dict) -> str:
    if "benchmark" not in raw:
        raise ValueError("Split YAML must define a 'benchmark' field.")
    benchmark_raw = raw.get("benchmark", "")
    if isinstance(benchmark_raw, list):
        if not benchmark_raw:
            raise ValueError("Split YAML benchmark list is empty.")
        benchmark = str(benchmark_raw[0]).strip()
    else:
        benchmark = str(benchmark_raw).strip()
    benchmark = benchmark.strip()
    if benchmark not in {*MATH_BENCHMARKS, "gsm8k", "gpqa", "aime", "ifeval", *HUMANEVAL_BENCHMARKS}:
        raise ValueError(f"Unsupported benchmark in split YAML: {benchmark!r}")
    return benchmark


def _parse_gpqa_variants(raw: dict) -> list[str]:
    variants_raw = raw.get("gpqa_variants", raw.get("variants", []))
    if isinstance(variants_raw, str):
        variants = [x.strip() for x in variants_raw.split(",") if x.strip()]
    elif isinstance(variants_raw, list):
        variants = [str(x).strip() for x in variants_raw if str(x).strip()]
    else:
        variants = []
    if not variants:
        return list(GPQA_VARIANTS)
    invalid = [v for v in variants if v not in GPQA_VARIANTS]
    if invalid:
        raise ValueError(f"Unsupported GPQA variants: {invalid}")
    return variants


def _parse_aime_variants(raw: dict) -> list[str]:
    variants_raw = raw.get("aime_variants", raw.get("variants", []))
    if isinstance(variants_raw, str):
        variants = [x.strip() for x in variants_raw.split(",") if x.strip()]
    elif isinstance(variants_raw, list):
        variants = [str(x).strip() for x in variants_raw if str(x).strip()]
    else:
        variants = []
    if not variants:
        return list(AIME_VARIANTS)
    invalid = [v for v in variants if v not in AIME_VARIANTS]
    if invalid:
        raise ValueError(f"Unsupported AIME variants: {invalid}")
    return variants
