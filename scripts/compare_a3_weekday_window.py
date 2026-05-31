#!/usr/bin/env python3
"""Compare A3 weekday adjustment windows on the 2026 test split only.

This keeps the main simplified review bundle untouched and writes a separate
comparison bundle under analysis_outputs_simplified_review/.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import analyze_congestion_formula as acf
    from . import run_formula_experiments as exp
    from . import run_simplified_formula_review as review
except ImportError:
    import analyze_congestion_formula as acf
    import run_formula_experiments as exp
    import run_simplified_formula_review as review


OUT_DIR = Path("analysis_outputs_simplified_review/weekday_window_experiment")
TEST_PERIOD = "2026"
FIXED_START = pd.Timestamp("2025-01-01")
FIXED_END = pd.Timestamp("2026-01-01")
CURRENT_VARIANT = "A3_core_current_90d"
FIXED_VARIANT = "A3_core_weekday_2025_full"


def a3_candidate() -> review.Candidate:
    for candidate in review.CANDIDATES:
        if candidate.name == "A3_core":
            return candidate
    raise RuntimeError("A3_core candidate not found.")


def blocks_for_2026(
    prepared: list[dict[str, object]],
) -> list[dict[str, object]]:
    return [block for block in prepared if str(block["test_period"]) == TEST_PERIOD]


def build_fixed_2025_weekday_table(modeling: pd.DataFrame) -> pd.DataFrame:
    subset = modeling[
        (modeling["timestamp"] >= FIXED_START) & (modeling["timestamp"] < FIXED_END)
    ].copy()
    if subset.empty:
        raise RuntimeError("No 2025 rows found for fixed weekday table.")
    return (
        subset.groupby(["restaurant", "dow", "slot_min"])["connected"]
        .mean()
        .rename("dow_recent_avg_target_fixed")
        .reset_index()
    )


def apply_fixed_weekday_table(
    frame: pd.DataFrame,
    fixed_table: pd.DataFrame,
) -> pd.DataFrame:
    out = frame.copy()
    fixed_lookup = fixed_table.rename(columns={"slot_min": "target_slot_min"})
    out = out.merge(
        fixed_lookup,
        on=["restaurant", "dow", "target_slot_min"],
        how="left",
    )
    out["dow_recent_avg_target"] = out["dow_recent_avg_target_fixed"].combine_first(
        out.get("dow_recent_avg_target")
    )
    fixed_adjust = (
        out["dow_recent_avg_target_fixed"] / out["baseline_target"].clip(lower=acf.EPS)
    )
    out["dow_adjust_target"] = fixed_adjust.combine_first(out["dow_adjust_target"]).fillna(1.0)
    out = out.drop(columns=["dow_recent_avg_target_fixed"])
    return out


def predict_a3_for_blocks(
    prepared: list[dict[str, object]],
    candidate: review.Candidate,
    variant_name: str,
    variant_label: str,
    fixed_table: pd.DataFrame | None = None,
) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for block in prepared:
        horizon = int(block["horizon"])
        test_period = str(block["test_period"])
        train_frame = block["train_frame"]
        test_frame = block["test_frame"]
        assert isinstance(train_frame, pd.DataFrame)
        assert isinstance(test_frame, pd.DataFrame)

        if fixed_table is not None:
            train_frame = apply_fixed_weekday_table(train_frame, fixed_table)
            test_frame = apply_fixed_weekday_table(test_frame, fixed_table)

        for model_group, train_group in train_frame.groupby("model_group"):
            test_group = test_frame[test_frame["model_group"] == model_group]
            if test_group.empty:
                continue
            result = review.fit_predict_group(train_group, test_group, horizon, candidate)
            if result is None:
                continue
            pred, q80_pred, train_residual_p80, holiday_beta, phase_betas, coeff = result
            out = test_group[
                [
                    "restaurant",
                    "model_group",
                    "target_meal_period",
                    "academic_phase",
                    "timestamp",
                    "date",
                    "target_timestamp",
                    "target_slot_min",
                    "dow",
                    "current_count",
                    "target_count",
                    "baseline_current",
                    "baseline_target",
                    "target_weekday_holiday",
                ]
            ].copy()
            out["variant"] = variant_name
            out["label"] = variant_label
            out["selection_role"] = "comparison"
            out["test_period"] = test_period
            out["horizon_min"] = horizon
            out["prediction"] = pred
            out["q80_prediction"] = q80_pred
            out["train_residual_p80"] = train_residual_p80
            out["holiday_beta"] = holiday_beta
            out["phase_residual_count"] = len(phase_betas)
            out["term_count"] = candidate.term_count
            out["abs_error"] = np.abs(out["target_count"] - out["prediction"])
            out["squared_error"] = (out["target_count"] - out["prediction"]) ** 2
            out["current_abs_delta"] = out["current_count"] - out["baseline_current"]
            ratio = out["current_count"] / out["baseline_current"].clip(lower=acf.RATIO_BASELINE_FLOOR)
            out["current_ratio_delta"] = ratio - 1.0
            out["formula_notes"] = candidate.notes
            out["coeff_intercept"] = float(coeff[0])
            out["coeff_baseline"] = float(coeff[1])
            rows.append(out)
    if not rows:
        return pd.DataFrame()
    result = pd.concat(rows, ignore_index=True)
    result["target_month"] = result["target_timestamp"].dt.to_period("M").astype(str)
    result["date"] = result["timestamp"].dt.strftime("%Y-%m-%d")
    result["target_date"] = result["target_timestamp"].dt.strftime("%Y-%m-%d")
    result["dow_label"] = result["dow"].map(
        {0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"}
    )
    return result


def comparison_table(summary: pd.DataFrame) -> pd.DataFrame:
    current = summary[summary["variant"].eq(CURRENT_VARIANT)][
        ["slice_type", "slice_value", "mae", "wape", "rmse", "observations"]
    ].rename(
        columns={
            "mae": "current_mae",
            "wape": "current_wape",
            "rmse": "current_rmse",
            "observations": "observations",
        }
    )
    fixed = summary[summary["variant"].eq(FIXED_VARIANT)][
        ["slice_type", "slice_value", "mae", "wape", "rmse"]
    ].rename(
        columns={
            "mae": "fixed_2025_mae",
            "wape": "fixed_2025_wape",
            "rmse": "fixed_2025_rmse",
        }
    )
    out = current.merge(fixed, on=["slice_type", "slice_value"], how="inner")
    out["delta_mae"] = out["fixed_2025_mae"] - out["current_mae"]
    out["delta_wape"] = out["fixed_2025_wape"] - out["current_wape"]
    out["delta_wape_pct"] = out["delta_wape"] / out["current_wape"].replace(0, np.nan)
    out["delta_rmse"] = out["fixed_2025_rmse"] - out["current_rmse"]
    return out.sort_values(["slice_type", "slice_value"]).reset_index(drop=True)


def write_readme(comparison: pd.DataFrame) -> None:
    overall = comparison[
        (comparison["slice_type"] == "overall") & (comparison["slice_value"] == "all")
    ]
    horizon = comparison[comparison["slice_type"] == "horizon"][
        ["slice_value", "current_wape", "fixed_2025_wape", "delta_wape_pct"]
    ].copy()
    lines = [
        "# A3 Weekday Window Comparison",
        "",
        "- 대상 수식: `A3_core`",
        "- 테스트 구간: `2026-01-01` ~ `2026-03-28`",
        "- 비교 대상 1: 현재 방식 (`요일 차이 비율`을 예측 시점 이전 최근 90일로 계산)",
        "- 비교 대상 2: 고정 방식 (`요일 차이 비율`을 2025년 전체 데이터로 한 번 계산)",
        "",
        "주의:",
        "- 이번 비교는 최신 리뷰 HTML을 바꾸지 않는다.",
        "- baseline/학사일정/나머지 피처 구조는 그대로 두고 `요일 차이 비율` 집계 방식만 바꿔 A3를 다시 적합했다.",
        "",
    ]
    if not overall.empty:
        row = overall.iloc[0]
        lines.extend(
            [
                "## Overall",
                "",
                f"- current_90d WAPE: `{row['current_wape']:.6f}`",
                f"- fixed_2025 WAPE: `{row['fixed_2025_wape']:.6f}`",
                f"- delta_wape_pct: `{row['delta_wape_pct']:.4%}`",
                f"- current_90d MAE: `{row['current_mae']:.4f}`",
                f"- fixed_2025 MAE: `{row['fixed_2025_mae']:.4f}`",
                "",
            ]
        )
    if not horizon.empty:
        lines.extend(["## By Horizon", ""])
        for row in horizon.sort_values("slice_value").itertuples(index=False):
            lines.append(
                f"- {row.slice_value}분: current `{row.current_wape:.6f}` vs fixed_2025 `{row.fixed_2025_wape:.6f}` "
                f"(delta `{row.delta_wape_pct:.4%}`)"
            )
        lines.append("")
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    candidate = a3_candidate()
    modeling, holiday_df = exp.load_modeling()
    prepared = blocks_for_2026(exp.prepare_frames(modeling, holiday_df))
    if not prepared:
        raise RuntimeError("No 2026 prepared blocks found.")

    fixed_table = build_fixed_2025_weekday_table(modeling)

    current_preds = predict_a3_for_blocks(
        prepared,
        candidate,
        CURRENT_VARIANT,
        "A3 current 90d weekday",
    )
    fixed_preds = predict_a3_for_blocks(
        prepared,
        candidate,
        FIXED_VARIANT,
        "A3 fixed full-2025 weekday",
        fixed_table=fixed_table,
    )

    current_preds.to_csv(OUT_DIR / "a3_current_90d_predictions_2026.csv.gz", index=False, compression="gzip")
    fixed_preds.to_csv(OUT_DIR / "a3_fixed_2025_predictions_2026.csv.gz", index=False, compression="gzip")

    summary = pd.concat(
        [
            review.summarize_predictions(current_preds),
            review.summarize_predictions(fixed_preds),
        ],
        ignore_index=True,
    )
    summary.to_csv(OUT_DIR / "summary.csv", index=False)

    comparison = comparison_table(summary)
    comparison.to_csv(OUT_DIR / "comparison.csv", index=False)
    write_readme(comparison)

    print(f"Wrote {OUT_DIR / 'summary.csv'}")
    print(f"Wrote {OUT_DIR / 'comparison.csv'}")
    print(f"Wrote {OUT_DIR / 'README.md'}")


if __name__ == "__main__":
    main()
