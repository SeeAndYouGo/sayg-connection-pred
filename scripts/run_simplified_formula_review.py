#!/usr/bin/env python3
"""Re-score simplified formula candidates and generate a review report.

This script leaves the main onepager and existing experiment outputs untouched.
It writes a separate review bundle focused on simpler, more explainable
additive formulas that keep error balanced across days, restaurants, and dates.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent))
import analyze_congestion_formula as acf  # noqa: E402
import export_playground_data as epd  # noqa: E402
import run_formula_experiments as exp  # noqa: E402


OUT_DIR = Path("analysis_outputs_simplified_review")
PRED_DIR = OUT_DIR / "predictions"
HORIZONS = [10, 20, 30, 60]
BENCHMARK_COMPOSITE = "COMBO1_safe_a3_c1_a4"
DEFAULT_SOURCE_KEEP = {"A4_current_final", "A3_core", "C1_l2_0_1"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--html-only",
        action="store_true",
        help="Reuse existing CSV outputs and regenerate only the review HTML.",
    )
    return parser.parse_args()


@dataclass(frozen=True)
class Candidate:
    name: str
    label: str
    selection_role: str
    include_academic: bool = True
    include_dow: bool = True
    include_phase_residual: bool = False
    include_weekday_holiday: bool = True
    include_momentum: bool = True
    include_recent_curve: bool = True
    l2_lambda: float | None = None
    notes: str = ""

    @property
    def term_count(self) -> int:
        flags = [
            True,  # baseline
            self.include_academic,
            self.include_dow,
            True,  # current absolute
            True,  # current ratio
            self.include_recent_curve,
            self.include_recent_curve,
            self.include_momentum,
            self.include_weekday_holiday,
            self.include_phase_residual,
        ]
        return int(sum(flags))

    @property
    def formula_text(self) -> str:
        lines = [
            "예측 혼잡도 = 예측 시각의 평소 기준선",
            "          + 학사일정 보정",
            "          + 요일 보정",
            "          + 현재 혼잡도 절대 차이 보정",
            "          + 현재 혼잡도 비율 차이 보정",
        ]
        if self.include_recent_curve:
            lines.append("          + (예측 시간이 60분 이하일 때) 최근 60분 상태 보정")
            lines.append("          + (예측 시간이 60분 이하일 때) 시간대 자연 변화 보정")
        if self.include_momentum:
            lines.append("          + (예측 시간이 30분 이하일 때) 직전 15분 흐름 보정")
        if self.include_weekday_holiday:
            lines.append("          + (평일 공휴일일 때) 평일 공휴일 추가 보정")
        if self.include_phase_residual:
            lines.append("          + (A4에서만) 학사 구간·요일·큰 시간대별 추가 안정화 보정")
        return "\n".join(lines)

    @property
    def kept_terms(self) -> list[str]:
        terms = [
            "baseline",
            "academic",
            "dow",
            "current_abs",
            "current_ratio",
        ]
        if self.include_recent_curve:
            terms.extend(["recent_state", "baseline_curve_change"])
        if self.include_momentum:
            terms.append("momentum")
        if self.include_weekday_holiday:
            terms.append("weekday_holiday_residual")
        if self.include_phase_residual:
            terms.append("phase_dow_time_residual")
        return terms


CANDIDATES = [
    Candidate(
        name="A4_current_final",
        label="Current Production-Style Formula",
        selection_role="fallback",
        include_phase_residual=True,
        notes="Current main HTML formula with hidden residual stabilization.",
    ),
    Candidate(
        name="A3_core",
        label="Core Simple Formula",
        selection_role="simple",
        notes="Baseline + academic + dow + current state + short-horizon flow, without hidden residuals.",
    ),
    Candidate(
        name="S1_A3_no_momentum",
        label="A3 Without Momentum",
        selection_role="simple",
        include_momentum=False,
        notes="Removes the 15-minute short-term trend term.",
    ),
    Candidate(
        name="S2_A3_no_weekday_holiday",
        label="A3 Without Weekday Holiday Residual",
        selection_role="simple",
        include_weekday_holiday=False,
        notes="Keeps the core formula but removes the weekday holiday residual correction.",
    ),
    Candidate(
        name="S3_A3_no_momentum_no_weekday_holiday",
        label="A3 Without Momentum and Holiday Residual",
        selection_role="simple",
        include_momentum=False,
        include_weekday_holiday=False,
        notes="Most compact A3-family formula among the direct candidates.",
    ),
    Candidate(
        name="C1_l2_0_1",
        label="Regularized Benchmark Source",
        selection_role="benchmark_source",
        include_phase_residual=True,
        l2_lambda=0.1,
        notes="Not a final simple-formula candidate; used as a long-horizon benchmark source.",
    ),
]


def candidate_map() -> dict[str, Candidate]:
    return {candidate.name: candidate for candidate in CANDIDATES}


def use_feature_flags(horizon: int, candidate: Candidate) -> tuple[bool, bool, bool]:
    use_momentum = candidate.include_momentum and horizon <= acf.MOMENTUM_MAX_HORIZON_MIN
    use_recent_curve = candidate.include_recent_curve and horizon <= acf.RECENT_CURVE_MAX_HORIZON_MIN
    use_ratio_clip = horizon > acf.RECENT_CURVE_MAX_HORIZON_MIN
    return use_momentum, use_recent_curve, use_ratio_clip


def design_matrix(frame: pd.DataFrame, horizon: int, candidate: Candidate) -> np.ndarray:
    use_momentum, use_recent_curve, use_ratio_clip = use_feature_flags(horizon, candidate)
    x = acf.additive_design_matrix(frame, use_momentum, use_recent_curve, use_ratio_clip).copy()
    if not candidate.include_academic:
        x[:, 2] = 0.0
    if not candidate.include_dow:
        x[:, 3] = 0.0
    if not candidate.include_recent_curve:
        x[:, 6] = 0.0
        x[:, 7] = 0.0
    if not candidate.include_momentum:
        x[:, 8] = 0.0
    return x


def fit_predict_group(
    train_group: pd.DataFrame,
    test_group: pd.DataFrame,
    horizon: int,
    candidate: Candidate,
) -> tuple[np.ndarray, np.ndarray, float, float, dict[str, float], np.ndarray] | None:
    if len(train_group) < acf.MIN_OBS_FOR_MODEL:
        return None

    restaurant = str(train_group["restaurant"].iloc[0])
    use_huber = not (restaurant == acf.DORM_RESTAURANT and horizon <= 30)
    x_train = design_matrix(train_group, horizon, candidate)
    y_train = train_group["target_count"].to_numpy(dtype=float)
    coeff = exp.fit_coeff(x_train, y_train, use_huber, candidate.l2_lambda)
    train_pred = np.maximum(x_train @ coeff, 0.0)

    holiday_beta = 0.0
    if candidate.include_weekday_holiday:
        holiday_beta = acf.fit_weekday_holiday_residual_beta(train_group, train_pred)
        train_pred = acf.apply_weekday_holiday_residual(train_group, train_pred, holiday_beta)

    phase_betas: dict[str, float] = {}
    if candidate.include_phase_residual:
        phase_betas = epd.fit_phase_dow_time_residual_betas(train_group, train_pred)
        train_pred = epd.apply_residual_betas(
            train_group,
            train_pred,
            epd.phase_dow_time_keys(train_group),
            phase_betas,
        )

    train_residual_p80 = float(np.quantile(y_train - train_pred, 0.8))

    x_test = design_matrix(test_group, horizon, candidate)
    pred = np.maximum(x_test @ coeff, 0.0)
    if candidate.include_weekday_holiday:
        pred = acf.apply_weekday_holiday_residual(test_group, pred, holiday_beta)
    if candidate.include_phase_residual:
        pred = epd.apply_residual_betas(
            test_group,
            pred,
            epd.phase_dow_time_keys(test_group),
            phase_betas,
        )
    pred = np.maximum(pred, 0.0)
    q80_pred = np.maximum(pred + train_residual_p80, 0.0)
    return pred, q80_pred, train_residual_p80, holiday_beta, phase_betas, coeff


def predict_candidate(prepared: list[dict[str, object]], candidate: Candidate) -> pd.DataFrame:
    rows: list[pd.DataFrame] = []
    for block in prepared:
        horizon = int(block["horizon"])
        test_period = str(block["test_period"])
        train_frame = block["train_frame"]
        test_frame = block["test_frame"]
        assert isinstance(train_frame, pd.DataFrame)
        assert isinstance(test_frame, pd.DataFrame)
        for model_group, train_group in train_frame.groupby("model_group"):
            test_group = test_frame[test_frame["model_group"] == model_group]
            if test_group.empty:
                continue
            result = fit_predict_group(train_group, test_group, horizon, candidate)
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
            out["variant"] = candidate.name
            out["label"] = candidate.label
            out["selection_role"] = candidate.selection_role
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


def benchmark_composite(predictions: dict[str, pd.DataFrame]) -> pd.DataFrame:
    base = predictions["A4_current_final"].set_index(
        ["restaurant", "model_group", "target_timestamp", "horizon_min"], drop=False
    ).sort_index()
    a3 = predictions["A3_core"].set_index(
        ["restaurant", "model_group", "target_timestamp", "horizon_min"], drop=False
    ).sort_index()
    c1 = predictions["C1_l2_0_1"].set_index(
        ["restaurant", "model_group", "target_timestamp", "horizon_min"], drop=False
    ).sort_index()

    source = pd.Series("A3_core", index=base.index)
    safe_mask = base["dow"].isin([4, 5, 6]) | base["academic_phase"].isin(
        ["spring_pre_semester", "spring_opening"]
    )
    long_mask = base["horizon_min"].isin([60, 90])
    source.loc[safe_mask] = "A4_current_final"
    source.loc[~safe_mask & long_mask] = "C1_l2_0_1"

    out = base.copy()
    out["source_variant"] = source.to_numpy()
    for variant_name, source_frame in [
        ("A3_core", a3),
        ("C1_l2_0_1", c1),
        ("A4_current_final", base),
    ]:
        mask = source.eq(variant_name)
        out.loc[mask, "prediction"] = source_frame.loc[mask, "prediction"].to_numpy()
        out.loc[mask, "q80_prediction"] = source_frame.loc[mask, "q80_prediction"].to_numpy()
        out.loc[mask, "train_residual_p80"] = source_frame.loc[mask, "train_residual_p80"].to_numpy()
        out.loc[mask, "term_count"] = source_frame.loc[mask, "term_count"].to_numpy()
    out = out.reset_index(drop=True)
    out["variant"] = BENCHMARK_COMPOSITE
    out["label"] = "Composite Benchmark"
    out["selection_role"] = "benchmark"
    out["term_count"] = 12
    out["formula_notes"] = "A4 on Fri-Sun and spring transition, C1 on other long horizons, A3 elsewhere."
    out["abs_error"] = np.abs(out["target_count"] - out["prediction"])
    out["squared_error"] = (out["target_count"] - out["prediction"]) ** 2
    return out


def prediction_path(name: str) -> Path:
    return PRED_DIR / f"{name}.csv.gz"


def write_predictions(df: pd.DataFrame, name: str) -> None:
    keep_cols = [
        "variant",
        "label",
        "selection_role",
        "test_period",
        "timestamp",
        "date",
        "target_timestamp",
        "target_date",
        "target_month",
        "restaurant",
        "model_group",
        "target_meal_period",
        "academic_phase",
        "dow",
        "dow_label",
        "horizon_min",
        "current_count",
        "target_count",
        "baseline_current",
        "baseline_target",
        "current_abs_delta",
        "current_ratio_delta",
        "prediction",
        "q80_prediction",
        "abs_error",
        "squared_error",
        "target_weekday_holiday",
        "train_residual_p80",
        "holiday_beta",
        "phase_residual_count",
        "term_count",
        "formula_notes",
        "coeff_intercept",
        "coeff_baseline",
    ]
    out = df[keep_cols].copy()
    out.to_csv(prediction_path(name), index=False, compression="gzip")


def metric_values(sub: pd.DataFrame) -> dict[str, float]:
    y = sub["target_count"].to_numpy(dtype=float)
    pred = sub["prediction"].to_numpy(dtype=float)
    baseline = sub["baseline_target"].to_numpy(dtype=float)
    err = y - pred
    base_err = y - baseline
    denom = float(np.maximum(np.abs(y).sum(), 1.0))
    stats = acf.metrics(y, pred)
    return {
        "observations": int(len(sub)),
        "mae": stats["mae"],
        "mape": stats["mape"],
        "rmse": stats["rmse"],
        "wape": float(np.abs(err).sum() / denom),
        "baseline_mae": float(np.mean(np.abs(base_err))) if len(y) else np.nan,
        "baseline_wape": float(np.abs(base_err).sum() / denom),
    }


def summarize_predictions(df: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add_rows(sub: pd.DataFrame, slice_type: str, slice_value: str) -> None:
        if sub.empty:
            return
        row = {
            "variant": str(sub["variant"].iloc[0]),
            "label": str(sub["label"].iloc[0]),
            "selection_role": str(sub["selection_role"].iloc[0]),
            "term_count": int(sub["term_count"].iloc[0]),
            "slice_type": slice_type,
            "slice_value": slice_value,
        }
        row.update(metric_values(sub))
        rows.append(row)

    add_rows(df, "overall", "all")
    add_rows(df[df["horizon_min"].isin([60, 90])], "long_horizon_60_90", "60_90")
    for horizon, sub in df.groupby("horizon_min"):
        add_rows(sub, "horizon", str(int(horizon)))
    for dow_label, sub in df.groupby("dow_label"):
        add_rows(sub, "dow", str(dow_label))
    for meal_key, sub in df.groupby(["restaurant", "target_meal_period"]):
        add_rows(sub, "restaurant_meal", f"{meal_key[0]}|{meal_key[1]}")
    for month, sub in df.groupby("target_month"):
        add_rows(sub, "month", str(month))
    return pd.DataFrame(rows)


def summarize_daily_error(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby(["variant", "label", "selection_role", "term_count", "target_date"], as_index=False)
        .agg(
            observations=("target_count", "size"),
            daily_mae=("abs_error", "mean"),
            daily_rmse=("squared_error", lambda s: float(np.sqrt(np.mean(s)))),
        )
    )
    summary = (
        grouped.groupby(["variant", "label", "selection_role", "term_count"], as_index=False)
        .agg(
            day_count=("target_date", "size"),
            daily_mae_mean=("daily_mae", "mean"),
            daily_mae_std=("daily_mae", "std"),
            daily_mae_p95=("daily_mae", lambda s: float(np.quantile(s, 0.95))),
            daily_mae_max=("daily_mae", "max"),
            daily_rmse_mean=("daily_rmse", "mean"),
        )
    )
    return summary


def add_reference_deltas(summary: pd.DataFrame, reference_name: str) -> pd.DataFrame:
    ref = summary[summary["variant"].eq(reference_name)][
        ["slice_type", "slice_value", "mae", "wape", "rmse"]
    ].rename(
        columns={
            "mae": "reference_mae",
            "wape": "reference_wape",
            "rmse": "reference_rmse",
        }
    )
    out = summary.merge(ref, on=["slice_type", "slice_value"], how="left")
    out["delta_mae_vs_A4"] = out["mae"] - out["reference_mae"]
    out["delta_wape_vs_A4"] = out["wape"] - out["reference_wape"]
    out["delta_wape_pct_vs_A4"] = out["delta_wape_vs_A4"] / out["reference_wape"].replace(0, np.nan)
    out["delta_rmse_vs_A4"] = out["rmse"] - out["reference_rmse"]
    return out


def make_selection_table(summary: pd.DataFrame, daily_stats: pd.DataFrame) -> pd.DataFrame:
    eligible = [c.name for c in CANDIDATES if c.selection_role in {"simple", "fallback"}]
    overall = summary[(summary["slice_type"] == "overall") & (summary["slice_value"] == "all")][
        ["variant", "label", "selection_role", "term_count", "mae", "wape", "rmse"]
    ].rename(columns={"mae": "overall_mae", "wape": "overall_wape", "rmse": "overall_rmse"})
    long_h = summary[(summary["slice_type"] == "long_horizon_60_90") & (summary["slice_value"] == "60_90")][
        ["variant", "wape", "mae"]
    ].rename(columns={"wape": "long_wape", "mae": "long_mae"})
    h90 = summary[(summary["slice_type"] == "horizon") & (summary["slice_value"] == "90")][
        ["variant", "mae", "wape"]
    ].rename(columns={"mae": "h90_mae", "wape": "h90_wape"})
    month_202603 = summary[(summary["slice_type"] == "month") & (summary["slice_value"] == "2026-03")][
        ["variant", "wape", "mae", "delta_wape_pct_vs_A4"]
    ].rename(
        columns={
            "wape": "march_2026_wape",
            "mae": "march_2026_mae",
            "delta_wape_pct_vs_A4": "march_2026_delta_pct_vs_A4",
        }
    )
    dow = summary[summary["slice_type"] == "dow"]
    dow_max = (
        dow.groupby("variant", as_index=False)["delta_wape_pct_vs_A4"]
        .max()
        .rename(columns={"delta_wape_pct_vs_A4": "max_dow_delta_pct_vs_A4"})
    )
    restaurant = summary[summary["slice_type"] == "restaurant_meal"]
    rest_max = (
        restaurant.groupby("variant", as_index=False)["delta_wape_pct_vs_A4"]
        .max()
        .rename(columns={"delta_wape_pct_vs_A4": "max_restaurant_meal_delta_pct_vs_A4"})
    )
    worst_rest = (
        restaurant.groupby("variant", as_index=False)["wape"]
        .max()
        .rename(columns={"wape": "worst_restaurant_meal_wape"})
    )
    daily = daily_stats[
        ["variant", "daily_mae_mean", "daily_mae_std", "daily_mae_p95", "daily_mae_max"]
    ]

    table = (
        overall.merge(long_h, on="variant", how="left")
        .merge(h90, on="variant", how="left")
        .merge(month_202603, on="variant", how="left")
        .merge(dow_max, on="variant", how="left")
        .merge(rest_max, on="variant", how="left")
        .merge(worst_rest, on="variant", how="left")
        .merge(daily, on="variant", how="left")
    )

    best_overall_mae = float(table[table["variant"].isin(eligible)]["overall_mae"].min())
    a4_row = table[table["variant"] == "A4_current_final"].iloc[0]
    table["mae_gate"] = table["overall_mae"] <= best_overall_mae * 1.02
    table["long_gate"] = ((table["long_wape"] - float(a4_row["long_wape"])) / float(a4_row["long_wape"])) <= 0.02
    table["dow_gate"] = table["max_dow_delta_pct_vs_A4"].fillna(0.0) <= 0.03
    table["restaurant_gate"] = table["max_restaurant_meal_delta_pct_vs_A4"].fillna(0.0) <= 0.05
    table["march_gate"] = table["march_2026_delta_pct_vs_A4"].fillna(0.0) <= 0.02
    table["passes_hard_gate"] = (
        table["mae_gate"]
        & table["long_gate"]
        & table["dow_gate"]
        & table["restaurant_gate"]
        & table["march_gate"]
    )
    table["selection_candidate"] = table["selection_role"].isin(["simple", "fallback"])
    table["winner_rank"] = np.nan

    simple_pass = table[
        table["selection_role"].eq("simple") & table["passes_hard_gate"]
    ].copy()
    if not simple_pass.empty:
        simple_pass = simple_pass.sort_values(
            ["term_count", "overall_mae", "h90_mae", "worst_restaurant_meal_wape", "overall_wape"]
        ).reset_index(drop=True)
        simple_pass["winner_rank"] = np.arange(1, len(simple_pass) + 1)
        winner = str(simple_pass.iloc[0]["variant"])
    else:
        winner = "A4_current_final"
        table.loc[table["variant"] == winner, "winner_rank"] = 1

    if not simple_pass.empty:
        table = table.merge(
            simple_pass[["variant", "winner_rank"]],
            on="variant",
            how="left",
            suffixes=("", "_simple"),
        )
        table["winner_rank"] = table["winner_rank_simple"].combine_first(table["winner_rank"])
        table = table.drop(columns=["winner_rank_simple"])

    table["winner"] = table["variant"].eq(winner)
    reasons: list[str] = []
    for _, row in table.iterrows():
        if row["winner"]:
            if row["variant"] == "A4_current_final" and row["selection_role"] != "simple":
                reasons.append("Simple candidates failed hard gates, so the current formula stays as fallback.")
            else:
                reasons.append("Passes all hard gates and wins the simplicity-first tie-break.")
        elif not row["selection_candidate"]:
            reasons.append("Benchmark only; excluded from final simple-formula selection.")
        elif not row["passes_hard_gate"]:
            failed = [
                name
                for name, ok in [
                    ("overall_mae", row["mae_gate"]),
                    ("long_horizon", row["long_gate"]),
                    ("dow_balance", row["dow_gate"]),
                    ("restaurant_balance", row["restaurant_gate"]),
                    ("march_2026", row["march_gate"]),
                ]
                if not bool(ok)
            ]
            reasons.append("Failed hard gate: " + ", ".join(failed))
        else:
            reasons.append("Passed hard gates but lost the simplicity-first tie-break.")
    table["selection_reason"] = reasons
    order = [
        "winner",
        "winner_rank",
        "variant",
        "label",
        "selection_role",
        "term_count",
        "overall_mae",
        "overall_wape",
        "long_wape",
        "h90_mae",
        "max_dow_delta_pct_vs_A4",
        "max_restaurant_meal_delta_pct_vs_A4",
        "march_2026_delta_pct_vs_A4",
        "daily_mae_p95",
        "passes_hard_gate",
        "selection_reason",
    ]
    return table.sort_values(["winner_rank", "selection_role", "overall_wape"], na_position="last")[order]


def summary_subset(summary: pd.DataFrame, variant: str, slice_type: str, order_col: str) -> pd.DataFrame:
    sub = summary[(summary["variant"] == variant) & (summary["slice_type"] == slice_type)].copy()
    if sub.empty:
        return sub
    return sub.sort_values(order_col).reset_index(drop=True)


def html_table(df: pd.DataFrame, columns: list[str], precision: int = 4) -> str:
    if df.empty:
        return "<p class='muted'>No rows</p>"
    work = df[columns].copy()
    for col in work.columns:
        if pd.api.types.is_float_dtype(work[col]):
            work[col] = work[col].map(lambda v: f"{v:.{precision}f}")
    head = "".join(f"<th>{col}</th>" for col in work.columns)
    body_rows = []
    for _, row in work.iterrows():
        body_rows.append("<tr>" + "".join(f"<td>{row[col]}</td>" for col in work.columns) + "</tr>")
    return "<table><thead><tr>" + head + "</tr></thead><tbody>" + "".join(body_rows) + "</tbody></table>"


def translate_weekday(value: str) -> str:
    mapping = {
        "mon": "월",
        "tue": "화",
        "wed": "수",
        "thu": "목",
        "fri": "금",
        "sat": "토",
        "sun": "일",
    }
    return mapping.get(str(value), str(value))


def translate_meal(value: str) -> str:
    mapping = {
        "breakfast": "아침",
        "lunch": "점심",
        "dinner": "저녁",
    }
    return mapping.get(str(value), str(value))


def prettify_variant(value: str) -> str:
    mapping = {
        "A4_current_final": "A4 운영형",
        "A3_core": "A3 설명형",
        "S1_A3_no_momentum": "A3 설명형 - 직전 15분 흐름 제거",
        "S2_A3_no_weekday_holiday": "A3 설명형 - 평일 공휴일 보정 제거",
        "S3_A3_no_momentum_no_weekday_holiday": "A3 설명형 - 두 보정 제거",
        "C1_l2_0_1": "정규화 비교 기준식",
        BENCHMARK_COMPOSITE: "혼합 비교 기준식",
    }
    return mapping.get(str(value), str(value))


def prettify_restaurant_meal(value: str) -> str:
    raw = str(value)
    if "|" not in raw:
        return raw
    restaurant, meal = raw.split("|", 1)
    return f"{restaurant} | {translate_meal(meal)}"


def write_html_report(
    summary: pd.DataFrame,
    daily_stats: pd.DataFrame,
    selection: pd.DataFrame,
    source_counts: pd.DataFrame,
) -> None:
    winner_row = selection[selection["winner"]].iloc[0]
    operational_row = selection[selection["variant"] == "A4_current_final"].iloc[0]
    explained_row = selection[selection["variant"] == "A3_core"].iloc[0]
    explained_candidate = candidate_map().get("A3_core")
    benchmark_row = selection[selection["variant"] == BENCHMARK_COMPOSITE]
    benchmark_text = ""
    if not benchmark_row.empty:
        benchmark = benchmark_row.iloc[0]
        benchmark_text = (
            f"<p><b>참고용 상한선:</b> 혼합 비교 기준식은 WAPE {benchmark['overall_wape']:.4f}까지 내려가지만, "
            "여러 수식을 섞어 쓰는 방식이라 단일 설명 수식으로 채택하지 않았다.</p>"
        )

    explained_daily = daily_stats[daily_stats["variant"] == "A3_core"].iloc[0]
    operational_daily = daily_stats[daily_stats["variant"] == "A4_current_final"].iloc[0]
    explained_formula = (
        explained_candidate.formula_text if explained_candidate is not None else "A3_core not found."
    )
    explained_formula_actual = "\n".join(
        [
            "예측 혼잡도",
            "= 절편",
            "+ (기준선 계수 × 예측 시각의 평소 기준선)",
            "+ (학사일정 계수 × 예측 시각의 평소 기준선 × 학사일정 차이)",
            "+ (요일 계수 × 예측 시각의 평소 기준선 × 요일 차이)",
            "+ (절대 차이 계수 × (현재 혼잡도 - 현재 시각 평소 기준선))",
            "+ (비율 차이 계수 × 예측 시각의 평소 기준선 × ((현재 혼잡도 / 현재 시각 평소 기준선) - 1))",
            "+ (최근 상태 계수 × 예측 시각의 평소 기준선 × (최근 60분 평균 혼잡도 / 최근 60분 기준선 평균 - 1)), 단 60분 이하 예측만",
            "+ (시간대 변화 계수 × ((예측 시각 평소 기준선 / 현재 시각 평소 기준선) - 1)), 단 60분 이하 예측만",
            "+ (직전 흐름 계수 × (현재 혼잡도 - 15분 전 혼잡도)), 단 30분 이하 예측만",
            "+ (평일 공휴일 계수 × 예측 시각의 평소 기준선), 단 평일 공휴일만",
        ]
    )

    coefficient_rows = pd.DataFrame(
        [
            {
                "item": "계수",
                "meaning": "각 파라미터 앞에 붙는 가중치다.",
                "how_prepared": "과거 데이터를 보고 식당별·식사구간별·예측시간별로 따로 추정해 저장한다.",
                "how_to_read": "계수가 크면 그 파라미터 영향이 크고, 음수면 해당 값이 커질수록 예측을 낮추는 방향으로 작동한다.",
            },
            {
                "item": "절편",
                "meaning": "모든 보정값과 기준선만으로 설명되지 않는 기본 시작값이다.",
                "how_prepared": "다른 계수들과 함께 과거 오차가 가장 작아지도록 같이 맞춘다.",
                "how_to_read": "식당별·식사구간별로 남는 기본 수준 차이를 보정하는 출발점으로 보면 된다.",
            },
            {
                "item": "플러스 기호",
                "meaning": "파라미터 원값을 그대로 더한다는 뜻이 아니라, '계수 × 보정값'을 더한다는 뜻이다.",
                "how_prepared": "각 항목은 먼저 보정값으로 계산되고, 그 다음 해당 항목의 계수가 곱해진다.",
                "how_to_read": "예를 들어 비율 차이값이 1이어도, 실제로는 '비율 차이 계수 × 예측 시각 기준선 × 1'이 더해진다.",
            },
        ]
    )

    coefficient_policy_rows = pd.DataFrame(
        [
            {
                "question": "계수는 언제 정해지나",
                "answer": "서비스 호출 시점마다 다시 계산하는 것이 아니라, 과거 학습 데이터를 모아 오프라인으로 한 번 학습해 둔다.",
            },
            {
                "question": "계수는 항상 고정인가",
                "answer": "한 번 배포된 계수표는 다음 재학습 전까지 고정이다. 날짜나 현재 혼잡도에 따라 실시간으로 바뀌는 것은 계수가 아니라 파라미터 값이다.",
            },
            {
                "question": "어떤 경우에 다른 계수를 쓰나",
                "answer": "식당, 식사구간, 예측시간이 달라지면 다른 계수표를 쓴다. 예를 들어 상록회관 점심 30분 후와 학생생활관 저녁 90분 후는 서로 다른 계수표를 쓴다.",
            },
            {
                "question": "요일이나 학사일정이 다르면 계수도 바뀌나",
                "answer": "아니다. 요일과 학사일정은 계수를 바꾸는 기준이 아니라, 같은 계수표 안으로 들어가는 입력값이다.",
            },
        ]
    )

    coefficient_inventory_html = "<p class='muted'>계수표 파일을 찾지 못했다.</p>"
    coeff_path = Path("analysis_outputs/formula_coefficients.csv")
    if coeff_path.exists():
        coeff_df = pd.read_csv(coeff_path)
        coefficient_inventory = pd.DataFrame(
            [
                {"item": "저장된 계수표 수", "value": len(coeff_df)},
                {"item": "식당 수", "value": coeff_df["restaurant"].nunique()},
                {"item": "식사구간 수", "value": coeff_df["target_meal_period"].nunique()},
                {"item": "예측시간 수", "value": coeff_df["horizon_min"].nunique()},
            ]
        )
        coefficient_inventory["value"] = coefficient_inventory["value"].astype(str)

        coefficient_selector = pd.DataFrame(
            [
                {
                    "step": "1",
                    "rule": "예측할 식당을 고른다.",
                    "example": "상록회관",
                },
                {
                    "step": "2",
                    "rule": "해당 식당의 식사구간을 고른다.",
                    "example": "점심",
                },
                {
                    "step": "3",
                    "rule": "예측시간을 고른다.",
                    "example": "30분 후",
                },
                {
                    "step": "4",
                    "rule": "그 조합에 맞는 계수표 1개를 가져와 수식에 넣는다.",
                    "example": "상록회관 | 점심 | 30분",
                },
            ]
        )

        coeff_example = coeff_df[
            (coeff_df["restaurant"] == "상록회관") & (coeff_df["target_meal_period"] == "lunch")
        ][
            [
                "horizon_min",
                "additive_baseline_beta",
                "additive_academic_delta_beta",
                "additive_dow_delta_beta",
                "additive_today_delta_beta",
                "additive_ratio_delta_beta",
                "additive_recent_state_beta",
                "additive_baseline_curve_beta",
                "additive_momentum_beta",
                "additive_weekday_holiday_beta",
            ]
        ].copy()
        coeff_example = coeff_example.rename(
            columns={
                "horizon_min": "예측시간(분)",
                "additive_baseline_beta": "기준선 계수",
                "additive_academic_delta_beta": "학사일정 계수",
                "additive_dow_delta_beta": "요일 계수",
                "additive_today_delta_beta": "절대 차이 계수",
                "additive_ratio_delta_beta": "비율 차이 계수",
                "additive_recent_state_beta": "최근 상태 계수",
                "additive_baseline_curve_beta": "시간대 변화 계수",
                "additive_momentum_beta": "직전 흐름 계수",
                "additive_weekday_holiday_beta": "평일 공휴일 계수",
            }
        )
        coefficient_inventory_html = (
            html_table(
                coefficient_inventory.rename(columns={"item": "항목", "value": "값"}),
                ["항목", "값"],
                precision=0,
            )
            + html_table(
                coefficient_selector.rename(
                    columns={"step": "단계", "rule": "계수표 선택 규칙", "example": "예시"}
                ),
                ["단계", "계수표 선택 규칙", "예시"],
                precision=4,
            )
            + "<p class='muted'>아래는 현재 운영형 계수표 파일에서 가져온 실제 계수 예시다. 같은 식당이라도 예측시간이 달라지면 계수가 달라진다.</p>"
            + html_table(
                coeff_example,
                [
                    "예측시간(분)",
                    "기준선 계수",
                    "학사일정 계수",
                    "요일 계수",
                    "절대 차이 계수",
                    "비율 차이 계수",
                    "최근 상태 계수",
                    "시간대 변화 계수",
                    "직전 흐름 계수",
                    "평일 공휴일 계수",
                ],
                precision=4,
            )
        )

    a3_parameter_rows = pd.DataFrame(
        [
            {
                "parameter": "평소 기준선 (`baseline`)",
                "when_used": "전체",
                "value_definition": "예측 대상 시각의 평소 혼잡도 기준선",
                "how_calculated": "식당별로 같은 예측 시각(예: 30분 뒤 12:10)의 과거 혼잡도를 모아 평균 기준선을 만든다.",
                "how_used_in_formula": "기준선 계수를 곱해 기본 뼈대로 사용한다.",
                "why_needed": "모든 보정이 이 기준선 위에 더해지므로, 수식의 출발점이 된다.",
            },
            {
                "parameter": "학사일정 보정 (`academic_delta`)",
                "when_used": "전체",
                "value_definition": "학사 구간에 따라 평소 기준선에서 벗어나는 반복 차이",
                "how_calculated": "각 날짜를 개강초/정규학기/방학/계절학기 같은 학사 구간으로 나눈 뒤, 구간별 평균 혼잡이 평소 기준선보다 얼마나 다른지 계산한다.",
                "how_used_in_formula": "학사일정 계수 × 예측 시각 평소 기준선 × 학사일정 차이 형태로 더한다.",
                "why_needed": "같은 점심시간이라도 학기 구간이 다르면 수요 수준이 달라지기 때문이다.",
            },
            {
                "parameter": "요일 보정 (`dow_delta`)",
                "when_used": "전체",
                "value_definition": "요일별 반복 패턴에 따른 평소 기준선 대비 차이",
                "how_calculated": "식당별·요일별·예측 시각 기준 평균 혼잡을 구하고, 이를 평소 기준선과 비교해 요일 보정값으로 만든다.",
                "how_used_in_formula": "요일 계수 × 예측 시각 평소 기준선 × 요일 차이 형태로 더한다.",
                "why_needed": "월요일 점심과 금요일 점심처럼 요일마다 반복적으로 다른 패턴이 나타나기 때문이다.",
            },
            {
                "parameter": "현재 혼잡도 절대 차이 (`current_abs_delta`)",
                "when_used": "전체",
                "value_definition": "현재 혼잡도가 현재 시각 평소 기준선보다 몇 명 높은지/낮은지",
                "how_calculated": "현재 관측값 - 현재 시각 평소 기준선으로 계산한다.",
                "how_used_in_formula": "절대 차이 계수 × (현재 혼잡도 - 현재 시각 평소 기준선) 형태로 더한다.",
                "why_needed": "오늘 지금 시점이 평소보다 절대적으로 얼마나 붐비는지를 가장 직접적으로 반영한다. 비율만 쓰면 작은 식당의 소수 변화가 과장될 수 있어, 실제 몇 명 차이인지를 함께 잡아줘야 한다.",
            },
            {
                "parameter": "현재 혼잡도 비율 차이 (`current_ratio_delta`)",
                "when_used": "전체",
                "value_definition": "현재 혼잡도가 현재 시각 평소 기준선 대비 몇 배 수준인지의 상대 차이",
                "how_calculated": "현재 관측값 / 현재 시각 평소 기준선 - 1로 계산한다.",
                "how_used_in_formula": "비율 차이 계수 × 예측 시각 평소 기준선 × ((현재 혼잡도 / 현재 시각 평소 기준선) - 1) 형태로 더한다. 여기서 -1은 평소와 같을 때 0이 되게 맞추기 위한 것이다.",
                "why_needed": "식당 규모가 달라도 오늘이 평소 대비 과열인지 한산한지를 상대적으로 비교할 수 있기 때문이다. 절대 차이만 쓰면 작은 식당과 큰 식당의 같은 인원 차이를 같은 강도로 보게 되어, 규모 차이에 따른 왜곡이 생길 수 있다.",
            },
            {
                "parameter": "최근 60분 상태 (`recent_state`)",
                "when_used": "60분 이하",
                "value_definition": "최근 60분 평균 혼잡이 평소 대비 얼마나 높은지의 상대 수준",
                "how_calculated": "최근 0/15/30/45/60분 관측값 평균과 해당 시점 평소 기준선 평균을 비교해 상대 차이를 만든다.",
                "how_used_in_formula": "최근 상태 계수 × 예측 시각 평소 기준선 × 최근 60분 상대 차이 형태로 더한다.",
                "why_needed": "짧은 예측 시간에서는 지금까지 이어진 오늘의 흐름이 당분간 유지되는 경우가 많기 때문이다. 현재 한 시점 값만 보면 일시적 흔들림에 민감할 수 있어, 최근 1시간의 평균 상태를 함께 봐야 더 안정적이다.",
            },
            {
                "parameter": "시간대 자연 변화 (`baseline_curve_change`)",
                "when_used": "60분 이하",
                "value_definition": "현재 시각 평소 기준선에서 예측 시각 평소 기준선으로 이동할 때의 자연스러운 증가/감소량",
                "how_calculated": "예측 시각 기준선과 현재 시각 기준선의 차이 또는 비율 변화로 계산한다.",
                "how_used_in_formula": "시간대 변화 계수 × ((예측 시각 평소 기준선 / 현재 시각 평소 기준선) - 1) 형태로 더한다.",
                "why_needed": "점심 피크 진입, 저녁 하락처럼 시간대 곡선 자체가 이동하는 효과를 따로 반영해야 하기 때문이다. 최근 상태만 보면 '오늘 얼마나 붐비냐'는 알 수 있어도, 시간이 지나며 원래 자연스럽게 오르거나 내려가는 흐름은 놓치게 된다.",
            },
            {
                "parameter": "직전 15분 흐름 (`momentum`)",
                "when_used": "30분 이하",
                "value_definition": "직전 15분 동안 혼잡도가 얼마나 빠르게 늘거나 줄었는지",
                "how_calculated": "현재 관측값 - 직전 15분 관측값으로 계산한다.",
                "how_used_in_formula": "직전 흐름 계수 × (현재 혼잡도 - 15분 전 혼잡도) 형태로 더한다.",
                "why_needed": "아주 짧은 예측 시간에서는 방금 전의 급상승/급하락 신호가 바로 다음 예측값에 영향을 주기 때문이다.",
            },
            {
                "parameter": "평일 공휴일 추가 보정 (`weekday_holiday_residual`)",
                "when_used": "평일 공휴일만",
                "value_definition": "주말이 아닌 공휴일에서만 남는 추가 오차 보정값",
                "how_calculated": "평일 공휴일 데이터만 따로 모아, 기본 수식으로도 설명되지 않고 남는 오차를 추정한 뒤 그 차이를 보정값으로 더한다.",
                "how_used_in_formula": "평일 공휴일 계수 × 예측 시각 평소 기준선 형태로 더한다.",
                "why_needed": "주말과는 다른 방식으로 운영되는 평일 공휴일 패턴을 최소 범위에서 보정해야 하기 때문이다.",
            },
        ]
    )

    difference_rows = pd.DataFrame(
        [
            {
                "item": "핵심 구조",
                "A3_core": "설명 가능한 본체 수식",
                "A4_current_final": "A3_core에 운영 안정화용 '남는 오차 보정층'을 추가",
            },
            {
                "item": "추가 항목",
                "A3_core": "없음",
                "A4_current_final": "학사 구간 × 요일 × 큰 시간대별 남는 오차 보정",
            },
            {
                "item": "장점",
                "A3_core": "더 단순하고 설명하기 쉬움",
                "A4_current_final": "주말/특정 학기 구간 편차를 더 안정적으로 방어",
            },
            {
                "item": "약점",
                "A3_core": "토·일 slice 오차가 더 커질 수 있음",
                "A4_current_final": "설명이 어려워지고 구조가 복잡해짐",
            },
            {
                "item": "이번 결론",
                "A3_core": "최종 설명 수식",
                "A4_current_final": "운영 추천 수식",
            },
        ]
    )

    top_candidates = selection[
        [
            "winner",
            "variant",
            "label",
            "term_count",
            "overall_mae",
            "overall_wape",
            "long_wape",
            "max_dow_delta_pct_vs_A4",
            "max_restaurant_meal_delta_pct_vs_A4",
            "march_2026_delta_pct_vs_A4",
            "passes_hard_gate",
            "selection_reason",
        ]
    ].copy()
    explained_weekday = summary_subset(summary, "A3_core", "dow", "slice_value")
    explained_restaurant = (
        summary_subset(summary, "A3_core", "restaurant_meal", "wape")
        .sort_values("wape", ascending=False)
        .head(8)
    )
    explained_month = summary_subset(summary, "A3_core", "month", "slice_value")
    a3_vs_a4_weekday = summary[
        summary["variant"].isin(["A3_core", "A4_current_final"]) & summary["slice_type"].eq("dow")
    ][["variant", "slice_value", "mae", "wape", "delta_wape_pct_vs_A4"]].copy()

    usage_rows = pd.DataFrame(
        [
            {
                "scenario": "평일만 서비스하거나, 설명 가능성이 가장 중요할 때",
                "recommended_formula": "A3_core",
                "why": "구조가 더 단순하고 전체 평균 오차도 더 낮다.",
            },
            {
                "scenario": "주말 포함 전체 운영에서 요일별 편차를 줄여야 할 때",
                "recommended_formula": "A4_current_final",
                "why": "A3_core 위에 남는 오차 보정층을 더해 토·일 편차를 방어한다.",
            },
        ]
    )

    a3_preparation_rows = pd.DataFrame(
        [
            {
                "parameter": "평소 기준선 (`baseline`)",
                "source_data": "정제된 식당별 시계열 혼잡도",
                "preparation": "식당별로 같은 예측 시각의 과거 혼잡도를 모아 평균 기준선을 만든다.",
            },
            {
                "parameter": "학사일정 보정 (`academic_delta`)",
                "source_data": "날짜, 학사일정 구간표",
                "preparation": "각 날짜를 개강초/정규학기/방학/계절학기 같은 학사 구간으로 나누고, 구간별 기준선 차이를 계산한다.",
            },
            {
                "parameter": "요일 보정 (`dow_delta`)",
                "source_data": "날짜, 요일, 예측 시각",
                "preparation": "식당별·요일별·예측 시각 기준 평균 혼잡을 구해 평소 기준선 대비 요일 보정값을 만든다.",
            },
            {
                "parameter": "현재 혼잡도 절대 차이 (`current_abs_delta`)",
                "source_data": "현재 시점 실제 혼잡도, 현재 시점 평소 기준선",
                "preparation": "현재 관측값 - 현재 시각 평소 기준선으로 계산한다.",
            },
            {
                "parameter": "현재 혼잡도 비율 차이 (`current_ratio_delta`)",
                "source_data": "현재 시점 실제 혼잡도, 현재 시점 평소 기준선",
                "preparation": "현재 관측값 / 현재 시각 평소 기준선 - 1로 계산한다. 식당 규모 차이를 줄이기 위한 상대 지표다.",
            },
            {
                "parameter": "최근 60분 상태 (`recent_state`)",
                "source_data": "최근 60분 실제 혼잡도, 같은 구간 평소 기준선",
                "preparation": "최근 0/15/30/45/60분 관측값 평균과 해당 기준선 평균을 비교해 상대 수준을 만든다.",
            },
            {
                "parameter": "시간대 자연 변화 (`baseline_curve_change`)",
                "source_data": "현재 시각 평소 기준선, 예측 시각 평소 기준선",
                "preparation": "예측 시각 기준선이 현재 시각 기준선보다 얼마나 높거나 낮은지 계산한다.",
            },
            {
                "parameter": "직전 15분 흐름 (`momentum`)",
                "source_data": "현재 시점 실제 혼잡도, 직전 15분 실제 혼잡도",
                "preparation": "현재 관측값 - 직전 15분 관측값으로 계산한다. 30분 이하 예측에서만 사용한다.",
            },
            {
                "parameter": "평일 공휴일 추가 보정 (`weekday_holiday_residual`)",
                "source_data": "공휴일 테이블, 예측 시각 기준선, 기본 수식 오차",
                "preparation": "주말이 아닌 공휴일 데이터만 따로 모아, 기본 수식으로 설명되지 않고 남는 오차를 보정값으로 추정한다.",
            },
        ]
    )

    a3_step_rows = pd.DataFrame(
        [
            {"step": "1", "action": "예측하려는 시각의 평소 기준선을 구한다.", "output": "평소 기준 혼잡도"},
            {"step": "2", "action": "날짜를 학사 구간과 요일로 바꿔 날짜 보정값을 만든다.", "output": "학사일정 보정, 요일 보정"},
            {"step": "3", "action": "현재 혼잡도가 평소보다 얼마나 높은지 절대 차이와 비율 차이로 계산한다.", "output": "현재 혼잡도 절대 차이, 현재 혼잡도 비율 차이"},
            {"step": "4", "action": "최근 60분 흐름과 시간대 자연 변화를 계산한다.", "output": "최근 60분 상태, 시간대 자연 변화"},
            {"step": "5", "action": "30분 이하 예측이면 직전 15분 변화량을 더한다.", "output": "직전 15분 흐름"},
            {"step": "6", "action": "평일 공휴일이면 마지막 추가 보정을 더한다.", "output": "평일 공휴일 추가 보정"},
        ]
    )

    top_candidates["variant"] = top_candidates["variant"].map(prettify_variant)
    top_candidates["winner"] = top_candidates["winner"].map({True: "채택", False: ""})
    top_candidates["passes_hard_gate"] = top_candidates["passes_hard_gate"].map({True: "통과", False: "탈락"})
    top_candidates["selection_reason"] = top_candidates["selection_reason"].replace(
        {
            "Simple candidates failed hard gates, so the current formula stays as fallback.": "단순 후보들이 요일별 균형 기준을 넘지 못해 A4 운영형을 유지했다.",
            "Benchmark only; excluded from final simple-formula selection.": "비교 기준용 수식이라 최종 단순 수식 선택에서는 제외했다.",
            "Failed hard gate: dow_balance": "요일별 균형 기준을 넘지 못했다.",
        }
    )
    top_candidates = top_candidates.rename(
        columns={
            "winner": "최종 채택",
            "variant": "수식안",
            "label": "역할",
            "term_count": "항목 수",
            "overall_mae": "전체 MAE",
            "overall_wape": "전체 WAPE",
            "long_wape": "60·90분 WAPE",
            "max_dow_delta_pct_vs_A4": "요일별 최대 WAPE 차이",
            "max_restaurant_meal_delta_pct_vs_A4": "식당·식사구간 최대 WAPE 차이",
            "march_2026_delta_pct_vs_A4": "2026-03 WAPE 차이",
            "passes_hard_gate": "운영 기준 통과",
            "selection_reason": "판단 이유",
        }
    )

    explained_weekday["slice_value"] = explained_weekday["slice_value"].map(translate_weekday)
    explained_weekday = explained_weekday.rename(
        columns={
            "slice_value": "요일",
            "mae": "MAE",
            "wape": "WAPE",
            "delta_wape_pct_vs_A4": "A4 대비 WAPE 차이",
        }
    )

    a3_vs_a4_weekday["variant"] = a3_vs_a4_weekday["variant"].map(prettify_variant)
    a3_vs_a4_weekday["slice_value"] = a3_vs_a4_weekday["slice_value"].map(translate_weekday)
    a3_vs_a4_weekday = a3_vs_a4_weekday.rename(
        columns={
            "variant": "수식안",
            "slice_value": "요일",
            "mae": "MAE",
            "wape": "WAPE",
            "delta_wape_pct_vs_A4": "A4 대비 WAPE 차이",
        }
    )

    explained_restaurant["slice_value"] = explained_restaurant["slice_value"].map(prettify_restaurant_meal)
    explained_restaurant = explained_restaurant.rename(
        columns={
            "slice_value": "식당 | 식사",
            "mae": "MAE",
            "wape": "WAPE",
            "delta_wape_pct_vs_A4": "A4 대비 WAPE 차이",
        }
    )

    explained_month = explained_month.rename(
        columns={
            "slice_value": "월",
            "mae": "MAE",
            "wape": "WAPE",
            "delta_wape_pct_vs_A4": "A4 대비 WAPE 차이",
        }
    )

    daily_stats = daily_stats.copy()
    daily_stats["variant"] = daily_stats["variant"].map(prettify_variant)
    daily_stats = daily_stats.rename(
        columns={
            "variant": "수식안",
            "daily_mae_mean": "일별 MAE 평균",
            "daily_mae_std": "일별 MAE 표준편차",
            "daily_mae_p95": "일별 MAE 상위 95%",
            "daily_mae_max": "일별 MAE 최대값",
        }
    )

    source_counts = source_counts.copy()
    source_counts["source_variant"] = source_counts["source_variant"].map(prettify_variant)
    source_counts = source_counts.rename(columns={"source_variant": "기준 수식", "rows": "행 수"})

    cards = f"""
      <div class="card-grid">
        <article class="card">
          <span>설명용 최종 수식</span>
          <strong>A3_core</strong>
          <em>기획/서비스 설명용 본체 수식</em>
        </article>
        <article class="card">
          <span>전체 요일 운영 수식</span>
          <strong>A4_current_final</strong>
          <em>주말 편차까지 방어하는 운영형 수식</em>
        </article>
        <article class="card">
          <span>A3 전체 MAE</span>
          <strong>{explained_row['overall_mae']:.2f}</strong>
          <em>A4: {operational_row['overall_mae']:.2f}</em>
        </article>
        <article class="card">
          <span>A3 일별 MAE p95</span>
          <strong>{explained_daily['daily_mae_p95']:.2f}</strong>
          <em>A4: {operational_daily['daily_mae_p95']:.2f}</em>
        </article>
      </div>
    """

    html = f"""<!doctype html>
<html lang="ko">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>학생식당 단순 수식 재검토</title>
  <style>
    :root {{
      --bg: #f2f5f7;
      --paper: #fff;
      --ink: #1f2933;
      --muted: #66788a;
      --line: #d5dce3;
      --teal: #0d7a66;
      --blue: #2f5f98;
      --soft: #f7fafc;
      --amber: #f6ead6;
    }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; background: var(--bg); color: var(--ink); font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Noto Sans KR", Arial, sans-serif; line-height: 1.5; }}
    main {{ width: min(1180px, calc(100% - 32px)); margin: 24px auto 40px; }}
    section {{ background: var(--paper); border: 1px solid var(--line); border-radius: 10px; padding: 24px; margin-bottom: 18px; }}
    h1, h2, h3, p {{ margin-top: 0; }}
    h1 {{ font-size: 30px; margin-bottom: 10px; }}
    h2 {{ font-size: 20px; margin-bottom: 12px; }}
    pre {{ background: var(--soft); border: 1px solid var(--line); border-radius: 8px; padding: 14px; overflow-x: auto; }}
    .lead {{ font-size: 16px; color: #304150; max-width: 880px; }}
    .card-grid {{ display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px; margin-top: 18px; }}
    .card {{ border: 1px solid var(--line); border-radius: 8px; padding: 14px; background: var(--soft); }}
    .card span {{ display: block; color: var(--muted); font-size: 12px; }}
    .card strong {{ display: block; font-size: 24px; margin: 4px 0; color: var(--teal); }}
    .card em {{ display: block; font-style: normal; color: var(--muted); font-size: 12px; }}
    .note {{ background: var(--amber); border-left: 4px solid #ad7a20; padding: 12px 14px; border-radius: 0 8px 8px 0; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid var(--line); padding: 8px 9px; text-align: left; vertical-align: top; }}
    th {{ background: var(--soft); }}
    .muted {{ color: var(--muted); }}
    @media (max-width: 860px) {{
      .card-grid {{ grid-template-columns: 1fr; }}
    }}
  </style>
</head>
<body>
  <main>
    <section>
      <h1>학생식당 단순 수식 재검토</h1>
      <p class="lead">이 문서는 <b>A3_core를 최종 설명 수식</b>으로 정리하고, <b>A4_current_final을 전체 요일 운영용 보정 수식</b>으로 함께 설명한다. 즉 <b>설명 우선이면 A3</b>, <b>주말까지 포함한 운영 안정성 우선이면 A4</b>로 읽는 것이 맞다.</p>
      {cards}
    </section>

    <section>
      <h2>먼저 이렇게 해석하면 된다</h2>
      <p><b>A3_core</b>는 서비스 문서와 기획 설명에 쓰는 본체 수식이다. <b>A4_current_final</b>은 이 본체 수식 위에 운영 안정화를 위한 숨은 추가 보정층을 더한 버전이다.</p>
      {html_table(usage_rows.rename(columns={"scenario": "적합한 상황", "recommended_formula": "추천 수식", "why": "이유"}), ["적합한 상황", "추천 수식", "이유"], precision=4)}
    </section>

    <section>
      <h2>A3_core 최종 설명 수식</h2>
      <p><b>A3_core</b>는 서비스/기획/개발 관점에서 설명하기 가장 좋은 핵심 수식이다. 구조가 단순하고, 각 항목이 무엇을 의미하는지 바로 해석할 수 있다.</p>
      {benchmark_text}
      <p class="muted">아래 첫 번째는 설명용 단순 표기이고, 두 번째는 실제 계산 구조를 풀어쓴 버전이다.</p>
      <pre>{explained_formula}</pre>
      <pre>{explained_formula_actual}</pre>
      <div class="note">
        <b>해석</b><br>
        A3_core는 "평소 기준선 + 날짜 효과 + 오늘 현재 상태 + 짧은 흐름"만으로 설명된다. 이 문서에서는 <b>target slot</b> 같은 표현 대신 <b>예측 시각</b>이라고 통일해 적었다. 중요한 점은 각 항목의 원값을 그대로 더하는 것이 아니라, <b>각 항목에 해당하는 계수를 곱한 뒤 더한다</b>는 것이다. 숨은 추가 보정을 빼도 전체 MAE와 60·90분 성능은 오히려 더 좋았지만, 토요일과 일요일의 편차가 커져 운영 수식으로는 바로 채택하지 않았다.
      </div>
    </section>

    <section>
      <h2>계수는 무엇인가</h2>
      <p class="muted">문서에서 말하는 "계수"는 각 파라미터 앞에 붙는 가중치다. 같은 파라미터라도 식당, 식사구간, 예측시간에 따라 계수가 달라진다.</p>
      {html_table(coefficient_rows.rename(columns={"item": "항목", "meaning": "뜻", "how_prepared": "어떻게 정하나", "how_to_read": "어떻게 읽으면 되나"}), ["항목", "뜻", "어떻게 정하나", "어떻게 읽으면 되나"], precision=4)}
      {html_table(coefficient_policy_rows.rename(columns={"question": "질문", "answer": "답변"}), ["질문", "답변"], precision=4)}
      {coefficient_inventory_html}
    </section>

    <section>
      <h2>A3_core와 A4 차이</h2>
      <p><b>A4_current_final</b>은 새로운 본체 수식이 아니라, 사실상 <b>A3_core + 운영 안정화용 추가 보정</b>으로 보는 것이 맞다.</p>
      {html_table(difference_rows.rename(columns={"item": "비교 항목", "A3_core": "A3 설명형", "A4_current_final": "A4 운영형"}), ["비교 항목", "A3 설명형", "A4 운영형"], precision=4)}
    </section>

    <section>
      <h2>A3 파라미터 설명</h2>
      <p class="muted">각 파라미터마다 값의 정의, 실제 계산 방법, 수식에서 쓰이는 방식, 그리고 왜 필요한지를 한 번에 보이도록 정리했다.</p>
      {html_table(a3_parameter_rows.rename(columns={"parameter": "파라미터", "when_used": "사용 시점", "value_definition": "값의 의미", "how_calculated": "어떻게 계산했는가", "how_used_in_formula": "수식에서 어떻게 쓰이나", "why_needed": "왜 필요한가"}), ["파라미터", "사용 시점", "값의 의미", "어떻게 계산했는가", "수식에서 어떻게 쓰이나", "왜 필요한가"], precision=4)}
    </section>

    <section>
      <h2>A3 파라미터 데이터 준비 방법</h2>
      <p class="muted">각 파라미터를 실제로 만들 때 어떤 원천 데이터를 쓰고 어떤 방식으로 가공하는지 적었다.</p>
      {html_table(a3_preparation_rows.rename(columns={"parameter": "파라미터", "source_data": "원천 데이터", "preparation": "준비 방법"}), ["파라미터", "원천 데이터", "준비 방법"], precision=4)}
    </section>

    <section>
      <h2>A3 계산 순서</h2>
      {html_table(a3_step_rows.rename(columns={"step": "단계", "action": "계산 내용", "output": "산출값"}), ["단계", "계산 내용", "산출값"], precision=4)}
    </section>

    <section>
      <h2>운영 추천식은 왜 A4인가</h2>
      <p><b>A4_current_final</b>은 운영 안정성 기준에서 통과했고, A3 계열은 모두 <code>요일별 균형 기준</code>을 넘지 못했다. 즉 평균 오차보다 <b>주말 편차 억제</b>를 더 중시하면 A4가 남는다.</p>
      <div class="note">
        <b>판단 기준</b><br>
        전체 MAE가 최저 후보 대비 2% 이내, 60·90분 WAPE가 A4 대비 2% 이내, 요일별 최대 WAPE 차이가 3% 이내, 식당×식사구간 최대 WAPE 차이가 5% 이내, 2026-03 WAPE가 A4 대비 2% 이내인 후보만 통과시켰다.
      </div>
    </section>

    <section>
      <h2>후보 비교</h2>
      {html_table(top_candidates, ["최종 채택", "수식안", "역할", "항목 수", "전체 MAE", "전체 WAPE", "60·90분 WAPE", "요일별 최대 WAPE 차이", "식당·식사구간 최대 WAPE 차이", "2026-03 WAPE 차이", "운영 기준 통과", "판단 이유"], precision=4)}
    </section>

    <section>
      <h2>A3 요일별 균형</h2>
      {html_table(explained_weekday, ["요일", "MAE", "WAPE", "A4 대비 WAPE 차이"], precision=4)}
    </section>

    <section>
      <h2>A3 vs A4 요일 비교</h2>
      <p class="muted">A3가 왜 운영 게이트에서 탈락했는지 보여주는 비교 표다.</p>
      {html_table(a3_vs_a4_weekday, ["수식안", "요일", "MAE", "WAPE", "A4 대비 WAPE 차이"], precision=4)}
    </section>

    <section>
      <h2>A3 식당별 민감 구간</h2>
      <p class="muted">A3 기준으로 WAPE가 높은 식당×식사구간 순으로 정렬했다.</p>
      {html_table(explained_restaurant, ["식당 | 식사", "MAE", "WAPE", "A4 대비 WAPE 차이"], precision=4)}
    </section>

    <section>
      <h2>A3 월별 추이</h2>
      {html_table(explained_month, ["월", "MAE", "WAPE", "A4 대비 WAPE 차이"], precision=4)}
    </section>

    <section>
      <h2>일별 안정성</h2>
      {html_table(daily_stats, ["수식안", "일별 MAE 평균", "일별 MAE 표준편차", "일별 MAE 상위 95%", "일별 MAE 최대값"], precision=4)}
    </section>

    <section>
      <h2>혼합 비교 기준식 구성</h2>
      {html_table(source_counts, ["기준 수식", "행 수"], precision=0)}
    </section>
  </main>
</body>
</html>
"""
    (OUT_DIR / "simplified_formula_review.html").write_text(html, encoding="utf-8")


def main() -> None:
    args = parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "run_config.json").write_text(
        json.dumps(
            {
                "reference": "A4_current_final",
                "benchmark_composite": BENCHMARK_COMPOSITE,
                "candidates": [asdict(candidate) | {"term_count": candidate.term_count} for candidate in CANDIDATES],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if args.html_only:
        summary = pd.read_csv(OUT_DIR / "candidate_summary.csv")
        daily_stats = pd.read_csv(OUT_DIR / "daily_error_stats.csv")
        selection = pd.read_csv(OUT_DIR / "selection_table.csv")
        source_counts = pd.read_csv(OUT_DIR / "benchmark_source_counts.csv")
        write_html_report(summary, daily_stats, selection, source_counts)
        print(f"Wrote {OUT_DIR / 'simplified_formula_review.html'}")
        return

    modeling, holiday_df = exp.load_modeling()
    prepared = exp.prepare_frames(modeling, holiday_df)

    summaries: list[pd.DataFrame] = []
    daily_rows: list[pd.DataFrame] = []
    stored_predictions: dict[str, pd.DataFrame] = {}

    for candidate in CANDIDATES:
        print(f"[candidate={candidate.name}] predicting...")
        preds = predict_candidate(prepared, candidate)
        write_predictions(preds, candidate.name)
        summaries.append(summarize_predictions(preds))
        daily_rows.append(summarize_daily_error(preds))
        if candidate.name in DEFAULT_SOURCE_KEEP:
            stored_predictions[candidate.name] = preds

    composite = benchmark_composite(stored_predictions)
    write_predictions(composite, BENCHMARK_COMPOSITE)
    summaries.append(summarize_predictions(composite))
    daily_rows.append(summarize_daily_error(composite))

    summary = pd.concat(summaries, ignore_index=True)
    summary = add_reference_deltas(summary, "A4_current_final")
    summary.to_csv(OUT_DIR / "candidate_summary.csv", index=False)

    daily_stats = pd.concat(daily_rows, ignore_index=True)
    daily_stats.to_csv(OUT_DIR / "daily_error_stats.csv", index=False)

    selection = make_selection_table(summary, daily_stats)
    selection.to_csv(OUT_DIR / "selection_table.csv", index=False)

    source_counts = (
        composite["source_variant"]
        .value_counts()
        .rename_axis("source_variant")
        .reset_index(name="rows")
    )
    source_counts.to_csv(OUT_DIR / "benchmark_source_counts.csv", index=False)

    winner_name = str(selection[selection["winner"]].iloc[0]["variant"])
    shutil.copy2(prediction_path(winner_name), OUT_DIR / "recommended_predictions.csv.gz")
    shutil.copy2(prediction_path("A4_current_final"), OUT_DIR / "current_a4_predictions.csv.gz")

    write_html_report(summary, daily_stats, selection, source_counts)

    print(f"Wrote {OUT_DIR / 'candidate_summary.csv'}")
    print(f"Wrote {OUT_DIR / 'daily_error_stats.csv'}")
    print(f"Wrote {OUT_DIR / 'selection_table.csv'}")
    print(f"Wrote {OUT_DIR / 'simplified_formula_review.html'}")
    print(f"Recommended winner: {winner_name}")


if __name__ == "__main__":
    main()
