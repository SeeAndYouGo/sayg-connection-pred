#!/usr/bin/env python3
"""Train the final A3 explainer using a weekday table from the full training window.

Outputs a self-contained bundle for the final explainer:
- metadata.json
- coefficients.csv
    - weekday_table_train_window.csv
- predictions_2026.csv.gz
- summary_2026.csv
- daily_stats_2026.csv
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
    from . import data_backend
except ImportError:
    import analyze_congestion_formula as acf
    import run_formula_experiments as exp
    import run_simplified_formula_review as review
    from compare_a3_weekday_window import apply_fixed_weekday_table
    import data_backend


OUT_DIR = Path("analysis_outputs_simplified_review/final_a3_2025_weekday")
EVAL_EXTRA_DIR = Path("2026-04-data")
TRAIN_END = pd.Timestamp("2026-01-01")
TEST_START = pd.Timestamp("2026-01-01")
FINAL_VARIANT = "A3_core_final_train_window_weekday_conservative"
FINAL_LABEL = "A3 final training-window weekday"
RISING_CURRENT_RATIO_CLIP_HORIZONS: set[int] = {10, 20, 30, 60}
RISING_CURRENT_RATIO_CLIP_UPPER = 3.2
RISING_RECENT_STATE_CLIP_HORIZONS: set[int] = {10, 20, 30, 60}
RISING_RECENT_STATE_RATIO_UPPER = 2.5

COEFF_COLS = [
    "coeff_intercept",
    "coeff_baseline",
    "coeff_academic",
    "coeff_dow",
    "coeff_today_abs",
    "coeff_today_ratio",
    "coeff_recent_state",
    "coeff_baseline_curve",
    "coeff_momentum",
]


def load_optional_eval_csvs() -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if not EVAL_EXTRA_DIR.exists():
        return pd.DataFrame(columns=["source_table", "connection_id", "connected", "restaurant", "raw_time"])
    for path in sorted(EVAL_EXTRA_DIR.glob("*.csv")):
        raw = pd.read_csv(path)
        required = {"connection_id", "connected", "restaurant", "time"}
        if not required.issubset(raw.columns):
            missing = sorted(required - set(raw.columns))
            raise RuntimeError(f"{path} is missing required columns: {missing}")
        frame = raw[list(required)].copy()
        frame["source_table"] = acf.PRIMARY_TABLE
        frame = frame.rename(columns={"time": "raw_time"})
        frames.append(frame[["source_table", "connection_id", "connected", "restaurant", "raw_time"]])
    if not frames:
        return pd.DataFrame(columns=["source_table", "connection_id", "connected", "restaurant", "raw_time"])
    return pd.concat(frames, ignore_index=True)


def load_modeling_with_eval_extension() -> tuple[pd.DataFrame, pd.DataFrame]:
    modeling, holiday_df, _ = data_backend.load_modeling_dataset(
        source="auto",
        dump_path=exp.DUMP_PATH,
        eval_extra_dir=EVAL_EXTRA_DIR,
    )
    return modeling, holiday_df


def a3_candidate() -> review.Candidate:
    for candidate in review.CANDIDATES:
        if candidate.name == "A3_core":
            return candidate
    raise RuntimeError("A3_core candidate not found.")


def use_rising_current_ratio_clip(horizon: int) -> bool:
    return horizon in RISING_CURRENT_RATIO_CLIP_HORIZONS


def use_rising_recent_state_clip(horizon: int) -> bool:
    return horizon in RISING_RECENT_STATE_CLIP_HORIZONS


def targeted_design_matrix(
    frame: pd.DataFrame,
    horizon: int,
    candidate: review.Candidate,
    use_current_ratio_clip: bool,
    use_recent_state_clip: bool,
) -> np.ndarray:
    x = review.design_matrix(frame, horizon, candidate)
    if not use_current_ratio_clip and not use_recent_state_clip:
        return x
    rising = frame["baseline_target"].to_numpy(dtype=float) > frame["baseline_current"].to_numpy(dtype=float)
    baseline_target = frame["baseline_target"].to_numpy(dtype=float)
    if use_current_ratio_clip:
        ratio = (
            frame["current_count"].to_numpy(dtype=float)
            / frame["baseline_current"].clip(lower=acf.RATIO_BASELINE_FLOOR).to_numpy(dtype=float)
        )
        ratio = np.where(rising, np.minimum(ratio, RISING_CURRENT_RATIO_CLIP_UPPER), ratio)
        x[:, 5] = baseline_target * (ratio - 1.0)
    if use_recent_state_clip:
        recent_ratio = np.where(baseline_target > 1e-9, x[:, 6] / baseline_target + 1.0, 1.0)
        recent_ratio = np.where(rising, np.minimum(recent_ratio, RISING_RECENT_STATE_RATIO_UPPER), recent_ratio)
        x[:, 6] = baseline_target * (recent_ratio - 1.0)
    return x


def fit_predict_group_targeted(
    train_group: pd.DataFrame,
    test_group: pd.DataFrame,
    horizon: int,
    candidate: review.Candidate,
) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, float], np.ndarray] | None:
    if len(train_group) < acf.MIN_OBS_FOR_MODEL:
        return None
    restaurant = str(train_group["restaurant"].iloc[0])
    use_huber = not (restaurant == acf.DORM_RESTAURANT and horizon <= 30)
    use_current_ratio_clip = use_rising_current_ratio_clip(horizon)
    use_recent_state_clip = use_rising_recent_state_clip(horizon)

    x_train = targeted_design_matrix(
        train_group,
        horizon,
        candidate,
        use_current_ratio_clip,
        use_recent_state_clip,
    )
    y_train = train_group["target_count"].to_numpy(dtype=float)
    coeff = exp.fit_coeff(x_train, y_train, use_huber, candidate.l2_lambda)
    train_pred = np.maximum(x_train @ coeff, 0.0)

    holiday_beta = 0.0
    if candidate.include_weekday_holiday:
        holiday_beta = acf.fit_weekday_holiday_residual_beta(train_group, train_pred)
        train_pred = acf.apply_weekday_holiday_residual(train_group, train_pred, holiday_beta)

    phase_betas: dict[str, float] = {}
    if candidate.include_phase_residual:
        phase_betas = review.epd.fit_phase_dow_time_residual_betas(train_group, train_pred)
        train_pred = review.epd.apply_residual_betas(
            train_group,
            train_pred,
            review.epd.phase_dow_time_keys(train_group),
            phase_betas,
        )

    train_residual_p80 = float(np.quantile(y_train - train_pred, 0.8))

    x_test = targeted_design_matrix(
        test_group,
        horizon,
        candidate,
        use_current_ratio_clip,
        use_recent_state_clip,
    )
    pred = np.maximum(x_test @ coeff, 0.0)
    q80_pred = pred + train_residual_p80

    if candidate.include_weekday_holiday:
        pred = acf.apply_weekday_holiday_residual(test_group, pred, holiday_beta)
        q80_pred = acf.apply_weekday_holiday_residual(test_group, q80_pred, holiday_beta)

    if candidate.include_phase_residual:
        keys = review.epd.phase_dow_time_keys(test_group)
        pred = review.epd.apply_residual_betas(test_group, pred, keys, phase_betas)
        q80_pred = review.epd.apply_residual_betas(test_group, q80_pred, keys, phase_betas)

    return pred, q80_pred, train_residual_p80, holiday_beta, phase_betas, coeff


def build_train_window_weekday_table(train_raw: pd.DataFrame) -> pd.DataFrame:
    return (
        train_raw.groupby(["restaurant", "dow", "slot_min"])["connected"]
        .mean()
        .rename("dow_recent_avg_target_fixed")
        .reset_index()
    )


def build_frames(
    modeling: pd.DataFrame,
    holiday_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    train_raw = modeling[modeling["timestamp"] < TRAIN_END].copy()
    test_raw = modeling[modeling["timestamp"] >= TEST_START].copy()
    if train_raw.empty or test_raw.empty:
        raise RuntimeError("Train/test split is empty.")

    periods = acf.build_initial_periods(train_raw)
    train = acf.add_period(train_raw, periods)
    test = acf.add_period(test_raw, periods)
    tables = acf.feature_tables(train)
    history_for_test = pd.concat([train, test], ignore_index=True)

    fixed_table = build_train_window_weekday_table(train_raw)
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
        blocks.append(
            {
                "horizon": horizon,
                "train_frame": train_frame,
                "test_frame": test_frame,
            }
        )
    return train_raw, test_raw, fixed_table, blocks


def fit_final_a3(
    blocks: list[dict[str, object]],
    candidate: review.Candidate,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    pred_rows: list[pd.DataFrame] = []
    coeff_rows: list[dict[str, object]] = []

    for block in blocks:
        horizon = int(block["horizon"])
        use_current_ratio_clip = use_rising_current_ratio_clip(horizon)
        use_recent_state_clip = use_rising_recent_state_clip(horizon)
        train_frame = block["train_frame"]
        test_frame = block["test_frame"]
        assert isinstance(train_frame, pd.DataFrame)
        assert isinstance(test_frame, pd.DataFrame)

        for model_group, train_group in train_frame.groupby("model_group"):
            test_group = test_frame[test_frame["model_group"] == model_group]
            if test_group.empty:
                continue
            result = fit_predict_group_targeted(train_group, test_group, horizon, candidate)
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
            out["variant"] = FINAL_VARIANT
            out["label"] = FINAL_LABEL
            out["selection_role"] = "final"
            out["test_period"] = "2026"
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
            if use_current_ratio_clip or use_recent_state_clip:
                out["formula_notes"] = (
                    "Final A3 retrained on 2024-05~2025-12 with a weekday table built from the full "
                    "training window. During rising baseline segments, current-ratio carry-over is softly "
                    f"capped at {RISING_CURRENT_RATIO_CLIP_UPPER:.1f}x and recent-state carry-over is softly "
                    f"capped at {RISING_RECENT_STATE_RATIO_UPPER:.1f}x."
                )
            else:
                out["formula_notes"] = (
                    "Final A3 retrained on 2024-05~2025-12 with a weekday table built from the full training window."
                )
            out["coeff_intercept"] = float(coeff[0])
            out["coeff_baseline"] = float(coeff[1])
            out["coeff_academic"] = float(coeff[2])
            out["coeff_dow"] = float(coeff[3])
            out["coeff_today_abs"] = float(coeff[4])
            out["coeff_today_ratio"] = float(coeff[5])
            out["coeff_recent_state"] = float(coeff[6])
            out["coeff_baseline_curve"] = float(coeff[7])
            out["coeff_momentum"] = float(coeff[8])
            pred_rows.append(out)

            coeff_rows.append(
                {
                    "restaurant": str(train_group["restaurant"].iloc[0]),
                    "model_group": str(model_group),
                    "target_meal_period": str(train_group["target_meal_period"].iloc[0]),
                    "horizon_min": horizon,
                    "formula_variant": FINAL_VARIANT,
                    "selection_role": "final",
                    "train_observations": int(len(train_group)),
                    "coeff_intercept": float(coeff[0]),
                    "coeff_baseline": float(coeff[1]),
                    "coeff_academic": float(coeff[2]),
                    "coeff_dow": float(coeff[3]),
                    "coeff_today_abs": float(coeff[4]),
                    "coeff_today_ratio": float(coeff[5]),
                    "coeff_recent_state": float(coeff[6]),
                    "coeff_baseline_curve": float(coeff[7]),
                    "coeff_momentum": float(coeff[8]),
                    "holiday_beta": float(holiday_beta),
                    "phase_residual_count": int(len(phase_betas)),
                }
            )

    if not pred_rows:
        raise RuntimeError("No final predictions were produced.")

    predictions = pd.concat(pred_rows, ignore_index=True)
    predictions["target_month"] = predictions["target_timestamp"].dt.to_period("M").astype(str)
    predictions["date"] = predictions["timestamp"].dt.strftime("%Y-%m-%d")
    predictions["target_date"] = predictions["target_timestamp"].dt.strftime("%Y-%m-%d")
    predictions["dow_label"] = predictions["dow"].map(
        {0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"}
    )
    coefficients = pd.DataFrame(coeff_rows).sort_values(
        ["restaurant", "target_meal_period", "horizon_min"]
    )
    return predictions, coefficients


def metric_dict(summary: pd.DataFrame, slice_type: str, slice_value: str) -> dict[str, float]:
    row = summary[(summary["slice_type"] == slice_type) & (summary["slice_value"] == slice_value)]
    if row.empty:
        raise KeyError(f"Missing summary row for {slice_type=} {slice_value=}")
    return row.iloc[0].to_dict()


def build_metadata(
    modeling: pd.DataFrame,
    train_raw: pd.DataFrame,
    test_raw: pd.DataFrame,
    fixed_table: pd.DataFrame,
    predictions: pd.DataFrame,
    summary: pd.DataFrame,
    daily_stats: pd.DataFrame,
) -> dict[str, object]:
    overall = metric_dict(summary, "overall", "all")
    baseline_wape = float(overall["baseline_wape"])
    baseline_improvement_pct = 1.0 - (float(overall["wape"]) / baseline_wape)
    return {
        "source_tables": ["connection", "connection_20241015"],
        "clean_observation_range": {
            "start": str(modeling["timestamp"].min()),
            "end": str(modeling["timestamp"].max()),
            "rows": int(len(modeling)),
        },
        "final_training_data": {
            "start": str(train_raw["timestamp"].min()),
            "end": str(train_raw["timestamp"].max()),
            "rows": int(len(train_raw)),
        },
        "final_evaluation_data": {
            "start": str(test_raw["timestamp"].min()),
            "end": str(test_raw["timestamp"].max()),
            "rows": int(len(test_raw)),
            "prediction_rows": int(len(predictions)),
        },
        "weekday_table_data": {
            "start": str(train_raw["timestamp"].min()),
            "end_exclusive": str(TRAIN_END),
            "rows": int(len(fixed_table)),
        },
        "overall_2026": {
            "mae": float(overall["mae"]),
            "wape": float(overall["wape"]),
            "rmse": float(overall["rmse"]),
            "baseline_mae": float(overall["baseline_mae"]),
            "baseline_wape": baseline_wape,
            "baseline_improvement_pct": baseline_improvement_pct,
        },
        "daily_2026": daily_stats.iloc[0].to_dict(),
    }


def write_readme(metadata: dict[str, object], summary: pd.DataFrame) -> None:
    overall = metadata["overall_2026"]
    day = metadata["daily_2026"]
    h10 = metric_dict(summary, "horizon", "10")
    h20 = metric_dict(summary, "horizon", "20")
    h30 = metric_dict(summary, "horizon", "30")
    h60 = metric_dict(summary, "horizon", "60")
    lines = [
        "# Final A3 (Training-Window Weekday Table)",
        "",
        "- 수식: `A3_core`",
        "- 최종 학습 데이터: 2024-05-08 ~ 2025-12-31",
        f"- 최종 평가 데이터: {metadata['final_evaluation_data']['start']} ~ {metadata['final_evaluation_data']['end']}",
        "- 요일 차이 비율: 최종 A3 학습 구간 전체(2024-05-08 ~ 2025-12-31)의 요일 × 5분 슬롯 평균",
        "## 2026-01~04 Holdout",
        "",
        f"- overall MAE: `{overall['mae']:.4f}`",
        f"- overall WAPE: `{overall['wape']:.6f}`",
        f"- baseline WAPE: `{overall['baseline_wape']:.6f}`",
        f"- baseline 대비 개선: `{overall['baseline_improvement_pct']:.2%}`",
        f"- 일별 MAE 평균: `{float(day['daily_mae_mean']):.4f}`",
        f"- 일별 MAE p95: `{float(day['daily_mae_p95']):.4f}`",
        "",
        "## By Horizon",
        "",
        f"- 10분: MAE `{float(h10['mae']):.4f}`, WAPE `{float(h10['wape']):.6f}`",
        f"- 20분: MAE `{float(h20['mae']):.4f}`, WAPE `{float(h20['wape']):.6f}`",
        f"- 30분: MAE `{float(h30['mae']):.4f}`, WAPE `{float(h30['wape']):.6f}`",
        f"- 60분: MAE `{float(h60['mae']):.4f}`, WAPE `{float(h60['wape']):.6f}`",
        "",
    ]
    (OUT_DIR / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    candidate = a3_candidate()
    modeling, holiday_df = load_modeling_with_eval_extension()
    train_raw, test_raw, fixed_table, blocks = build_frames(modeling, holiday_df)
    predictions, coefficients = fit_final_a3(blocks, candidate)

    summary = review.summarize_predictions(predictions)
    daily_stats = review.summarize_daily_error(predictions)
    metadata = build_metadata(modeling, train_raw, test_raw, fixed_table, predictions, summary, daily_stats)

    predictions.to_csv(OUT_DIR / "predictions_2026.csv.gz", index=False, compression="gzip")
    coefficients.to_csv(OUT_DIR / "coefficients.csv", index=False)
    fixed_table.to_csv(OUT_DIR / "weekday_table_train_window.csv", index=False)
    summary.to_csv(OUT_DIR / "summary_2026.csv", index=False)
    daily_stats.to_csv(OUT_DIR / "daily_stats_2026.csv", index=False)
    (OUT_DIR / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    write_readme(metadata, summary)

    print(f"Wrote {OUT_DIR / 'predictions_2026.csv.gz'}")
    print(f"Wrote {OUT_DIR / 'coefficients.csv'}")
    print(f"Wrote {OUT_DIR / 'summary_2026.csv'}")
    print(f"Wrote {OUT_DIR / 'metadata.json'}")


if __name__ == "__main__":
    main()
