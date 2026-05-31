#!/usr/bin/env python3
"""Train the final A3 explainer with DOW-aware baselines.

Variant of build_final_a3_2025_weekday.py where `baseline_current` and
`baseline_target` are sourced from the DOW-specific 2025 weekday table rather
than the weekday-averaged slot baseline. This decouples the day-of-week level
effect from the today_ratio carry-over term, which the prior model conflated
and caused Friday peak over-prediction at 제1/2/3학생회관.

Outputs to analysis_outputs_simplified_review/final_a3_dow_baseline/.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import analyze_congestion_formula as acf
    from . import run_formula_experiments as exp
    from . import run_simplified_formula_review as review
    from .compare_a3_weekday_window import apply_fixed_weekday_table
    from . import build_final_a3_2025_weekday as base
except ImportError:
    import analyze_congestion_formula as acf
    import run_formula_experiments as exp
    import run_simplified_formula_review as review
    from compare_a3_weekday_window import apply_fixed_weekday_table
    import build_final_a3_2025_weekday as base


OUT_DIR = Path("analysis_outputs_simplified_review/final_a3_dow_baseline")
FINAL_VARIANT = "A3_core_final_dow_baseline"
FINAL_LABEL = "A3 final DOW-aware baseline"


def apply_dow_baseline(
    frame: pd.DataFrame,
    fixed_table: pd.DataFrame,
    history_data: pd.DataFrame,
) -> pd.DataFrame:
    """Override baseline_current / baseline_target with DOW-specific values and
    recompute dependent features (recent_state, baseline_curve)."""
    out = frame.copy()

    # baseline_target: DOW-aware. apply_fixed_weekday_table already populated
    # dow_recent_avg_target from the fixed table; use it where available.
    out["baseline_target"] = out["dow_recent_avg_target"].combine_first(
        out["baseline_target"]
    )

    # baseline_current: DOW-aware lookup at the *current* slot.
    cur_lookup = fixed_table.rename(
        columns={"dow_recent_avg_target_fixed": "dow_baseline_current"}
    )[["restaurant", "dow", "slot_min", "dow_baseline_current"]]
    out = out.merge(cur_lookup, on=["restaurant", "dow", "slot_min"], how="left")
    out["baseline_current"] = out["dow_baseline_current"].combine_first(
        out["baseline_current"]
    )
    out = out.drop(columns=["dow_baseline_current"])

    # After override, dow_adjust_target is redundant; pin to 1 so the
    # coeff_dow term contributes nothing (level absorbed into baseline_target).
    out["dow_adjust_target"] = 1.0
    out["base_multiplicative"] = (
        out["baseline_target"].clip(lower=acf.EPS)
        * out["academic_factor"].clip(lower=acf.EPS)
    )

    # Recompute baseline_curve_ratio_delta with the new baselines.
    out["baseline_curve_ratio_delta"] = (
        out["baseline_target"]
        / out["baseline_current"].clip(lower=acf.RATIO_BASELINE_FLOOR)
        - 1.0
    ).fillna(0.0)

    # Recompute recent_state_ratio_delta_scaled from scratch using DOW-aware
    # baselines at each offset. Mirrors add_recent_state_features but with a
    # (restaurant, dow, slot_min) lookup instead of (restaurant, slot_min).
    offsets = list(range(0, acf.RECENT_STATE_MINUTES + 1, acf.RECENT_STATE_STEP_MINUTES))
    history = history_data[["restaurant", "timestamp", "connected"]].copy()
    baseline_lookup_table = fixed_table.rename(
        columns={"slot_min": "lookup_slot_min", "dow_recent_avg_target_fixed": "lookup_baseline"}
    )[["restaurant", "dow", "lookup_slot_min", "lookup_baseline"]]

    out = out.reset_index(drop=True)
    count_cols: list[str] = []
    baseline_cols: list[str] = []
    aux_cols: list[str] = []
    for offset in offsets:
        lookup_time_col = f"_rs_lookup_ts_{offset}"
        count_col = f"_rs_count_{offset}"
        baseline_col = f"_rs_baseline_{offset}"
        out[lookup_time_col] = out["timestamp"] - pd.to_timedelta(offset, unit="m")
        aux_cols.append(lookup_time_col)

        count_lookup = out[["restaurant", lookup_time_col]].copy()
        count_lookup["row_id"] = np.arange(len(out))
        count_lookup = count_lookup.merge(
            history,
            left_on=["restaurant", lookup_time_col],
            right_on=["restaurant", "timestamp"],
            how="left",
        )
        out[count_col] = count_lookup.sort_values("row_id")["connected"].to_numpy()
        count_cols.append(count_col)

        baseline_join = out[["restaurant", "dow", "slot_min"]].copy()
        baseline_join["row_id"] = np.arange(len(out))
        baseline_join["lookup_slot_min"] = (
            baseline_join["slot_min"] - offset
        ) % (24 * 60)
        baseline_join = baseline_join.merge(
            baseline_lookup_table,
            on=["restaurant", "dow", "lookup_slot_min"],
            how="left",
        )
        out[baseline_col] = baseline_join.sort_values("row_id")["lookup_baseline"].to_numpy()
        baseline_cols.append(baseline_col)

    recent_count_avg = out[count_cols].mean(axis=1)
    recent_baseline_avg = out[baseline_cols].mean(axis=1)
    out["recent_state_ratio_delta_scaled"] = (
        out["baseline_target"]
        * (recent_count_avg / recent_baseline_avg.clip(lower=acf.RATIO_BASELINE_FLOOR) - 1.0)
    ).fillna(0.0)

    # today_ratio_delta_scaled is recomputed inside design_matrix from
    # baseline_current/baseline_target/current_count, so no work needed here.

    out = out.drop(columns=aux_cols + count_cols + baseline_cols)
    return out


def build_frames(
    modeling: pd.DataFrame,
    holiday_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    train_raw = modeling[modeling["timestamp"] < base.TRAIN_END].copy()
    test_raw = modeling[modeling["timestamp"] >= base.TEST_START].copy()
    if train_raw.empty or test_raw.empty:
        raise RuntimeError("Train/test split is empty.")

    periods = acf.build_initial_periods(train_raw)
    train = acf.add_period(train_raw, periods)
    test = acf.add_period(test_raw, periods)
    tables = acf.feature_tables(train)
    history_for_test = pd.concat([train, test], ignore_index=True)

    fixed_table = base.build_train_window_weekday_table(train_raw)
    blocks: list[dict[str, object]] = []
    for horizon in review.HORIZONS:
        train_frame = acf.add_model_groups(
            acf.make_model_frame(train, tables, horizon, train, holiday_df)
        )
        test_frame = acf.add_model_groups(
            acf.make_model_frame(test, tables, horizon, history_for_test, holiday_df)
        )
        train_frame = apply_fixed_weekday_table(train_frame, fixed_table)
        test_frame = apply_fixed_weekday_table(test_frame, fixed_table)
        train_frame = apply_dow_baseline(train_frame, fixed_table, train)
        test_frame = apply_dow_baseline(test_frame, fixed_table, history_for_test)
        blocks.append(
            {
                "horizon": horizon,
                "train_frame": train_frame,
                "test_frame": test_frame,
            }
        )
    return train_raw, test_raw, fixed_table, blocks


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    candidate = base.a3_candidate()
    modeling, holiday_df = base.load_modeling_with_eval_extension()
    train_raw, test_raw, fixed_table, blocks = build_frames(modeling, holiday_df)

    # Reuse the parent module's fit logic — it reads features from the frames
    # we already overrode, so it picks up the DOW-aware baselines naturally.
    predictions, coefficients = base.fit_final_a3(blocks, candidate)
    predictions["variant"] = FINAL_VARIANT
    predictions["label"] = FINAL_LABEL
    coefficients["formula_variant"] = FINAL_VARIANT

    summary = review.summarize_predictions(predictions)
    daily_stats = review.summarize_daily_error(predictions)
    metadata = base.build_metadata(modeling, train_raw, test_raw, fixed_table, predictions, summary, daily_stats)
    metadata["variant"] = FINAL_VARIANT
    metadata["note"] = (
        "DOW-aware baseline: baseline_current and baseline_target are sourced "
        "from the DOW-specific 2025 weekday table. dow_adjust_target is pinned "
        "to 1.0; dow level is absorbed into baseline_target itself, so the "
        "today_ratio term measures today-vs-DOW deviation only."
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
    base.write_readme.__wrapped__ if hasattr(base.write_readme, "__wrapped__") else None
    # Reuse parent's README writer (it just reads the summary/metadata).
    _orig_out_dir = base.OUT_DIR
    base.OUT_DIR = OUT_DIR
    try:
        base.write_readme(metadata, summary)
    finally:
        base.OUT_DIR = _orig_out_dir

    print(f"Wrote {OUT_DIR / 'predictions_2026.csv.gz'}")
    print(f"Wrote {OUT_DIR / 'coefficients.csv'}")
    print(f"Wrote {OUT_DIR / 'summary_2026.csv'}")
    print(f"Wrote {OUT_DIR / 'metadata.json'}")


if __name__ == "__main__":
    main()
