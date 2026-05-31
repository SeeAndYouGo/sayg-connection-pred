#!/usr/bin/env python3
"""Lean variant of final A3 DOW-aware model: drops the momentum (직전 흐름) term.

Compared to build_final_a3_dow_baseline.py, this variant zeros out the momentum
column in the design matrix before fitting so the remaining coefficients pick
up any signal momentum was carrying. Used to test whether momentum is doing
real work or absorbing noise.

The DOW term is already exactly 0 in the DOW-aware build (dow_adjust_target is
pinned to 1.0), so dropping it is a no-op for predictions — covered separately
as a structural relabel rather than a re-fit.

Outputs to analysis_outputs_simplified_review/final_a3_dow_baseline_lean/.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import pandas as pd

try:
    from . import run_simplified_formula_review as review
    from . import build_final_a3_2025_weekday as base
    from . import build_final_a3_dow_baseline as dow
except ImportError:
    import run_simplified_formula_review as review
    import build_final_a3_2025_weekday as base
    import build_final_a3_dow_baseline as dow


OUT_DIR = Path("analysis_outputs_simplified_review/final_a3_dow_baseline_lean")
FINAL_VARIANT = "A3_core_final_dow_baseline_lean"
FINAL_LABEL = "A3 final DOW-aware baseline, no momentum"


def lean_candidate() -> review.Candidate:
    base_candidate = base.a3_candidate()
    return replace(base_candidate, include_momentum=False, name=FINAL_VARIANT, label=FINAL_LABEL)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    candidate = lean_candidate()
    modeling, holiday_df = base.load_modeling_with_eval_extension()
    train_raw, test_raw, fixed_table, blocks = dow.build_frames(modeling, holiday_df)

    predictions, coefficients = base.fit_final_a3(blocks, candidate)
    predictions["variant"] = FINAL_VARIANT
    predictions["label"] = FINAL_LABEL
    coefficients["formula_variant"] = FINAL_VARIANT

    summary = review.summarize_predictions(predictions)
    daily_stats = review.summarize_daily_error(predictions)
    metadata = base.build_metadata(modeling, train_raw, test_raw, fixed_table, predictions, summary, daily_stats)
    metadata["variant"] = FINAL_VARIANT
    metadata["note"] = (
        "Lean DOW-aware variant: same as final_a3_dow_baseline but with the "
        "momentum (직전 흐름) term forced to 0 in the design matrix before "
        "fitting, so the remaining coefficients absorb any signal momentum "
        "was carrying."
    )

    predictions.to_csv(OUT_DIR / "predictions_2026.csv.gz", index=False, compression="gzip")
    coefficients.to_csv(OUT_DIR / "coefficients.csv", index=False)
    fixed_table.to_csv(OUT_DIR / "weekday_table_train_window.csv", index=False)
    summary.to_csv(OUT_DIR / "summary_2026.csv", index=False)
    daily_stats.to_csv(OUT_DIR / "daily_stats_2026.csv", index=False)
    (OUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    _orig_out_dir = base.OUT_DIR
    base.OUT_DIR = OUT_DIR
    try:
        base.write_readme(metadata, summary)
    finally:
        base.OUT_DIR = _orig_out_dir

    print(f"Wrote {OUT_DIR / 'predictions_2026.csv.gz'}")


if __name__ == "__main__":
    main()
