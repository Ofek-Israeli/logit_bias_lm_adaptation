from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "delta"))
from checkpoint_utils import enrich_bias_metadata


def test_enrich_bias_metadata_contains_domain_fields():
    md = enrich_bias_metadata(
        {"a": 1},
        value_domain="delta",
        pipeline_mode="paper_z_first",
        paper_faithful_mode=True,
        ffn_target_space="z",
        ffn_output_postprocess={"center_to_delta": True},
    )
    assert md["value_domain"] == "delta"
    assert md["pipeline_mode"] == "paper_z_first"
    assert md["ffn_target_space"] == "z"
    assert md["ffn_output_postprocess"]["center_to_delta"] is True

