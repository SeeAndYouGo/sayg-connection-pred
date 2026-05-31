#!/usr/bin/env python3
"""Run independent formula-selection experiments.

This script deliberately writes only experiment outputs. It does not update the
main onepager, playground data, peak charts, or production model scripts.
"""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import analyze_congestion_formula as acf
    from . import data_backend
    from . import export_playground_data as epd
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent))
    import analyze_congestion_formula as acf  # noqa: E402
    import data_backend  # noqa: E402
    import export_playground_data as epd  # noqa: E402


RANDOM_SEED = 20260419
np.random.seed(RANDOM_SEED)

DUMP_PATH = Path("seeandyougo_dump.sql")
EVAL_EXTRA_DIR = Path("2026-04-data")
OUT_DIR = Path("analysis_outputs")
EXP_DIR = OUT_DIR / "experiments"
VALIDATION_FULL_PATH = OUT_DIR / "validation_metrics_full.csv"
SUMMARY_MATRIX_PATH = EXP_DIR / "summary_matrix.csv"
SUMMARY_MD_PATH = OUT_DIR / "experiment_summary.md"

HORIZONS = [10, 20, 30, 60]
REFERENCE_VARIANT = "A4_current_final"
PARAM_NAMES = [
    "intercept",
    "baseline",
    "academic_delta",
    "dow_delta",
    "today_abs_delta",
    "today_ratio_delta",
    "recent_state",
    "baseline_curve",
    "momentum",
]


@dataclass(frozen=True)
class Variant:
    family: str
    code: str
    label: str
    include_academic: bool = True
    include_dow: bool = True
    include_phase_dow_time_residual: bool = True
    remove_recent_curve_60: bool = False
    scale_recent_curve_60: float | None = None
    scale_ratio_90: float | None = None
    l2_lambda: float | None = None
    cv_lambda: bool = False

    @property
    def name(self) -> str:
        return f"{self.code}_{self.label}"


VARIANTS = [
    Variant("A", "A0", "no_academic_no_dow", include_academic=False, include_dow=False, include_phase_dow_time_residual=False),
    Variant("A", "A1", "academic_only", include_academic=True, include_dow=False, include_phase_dow_time_residual=False),
    Variant("A", "A2", "dow_only", include_academic=False, include_dow=True, include_phase_dow_time_residual=False),
    Variant("A", "A3", "academic_dow", include_academic=True, include_dow=True, include_phase_dow_time_residual=False),
    Variant("A", "A4", "current_final", include_academic=True, include_dow=True, include_phase_dow_time_residual=True),
    Variant("B", "B0", "current_final", include_academic=True, include_dow=True, include_phase_dow_time_residual=True),
    Variant("B", "B1", "no_recent_curve_60", remove_recent_curve_60=True),
    Variant("B", "B2", "half_recent_curve_60", scale_recent_curve_60=0.5),
    Variant("B", "B3", "quarter_recent_curve_60", scale_recent_curve_60=0.25),
    Variant("B", "B4", "half_ratio_90", scale_ratio_90=0.5),
    Variant("B", "B5", "quarter_ratio_90", scale_ratio_90=0.25),
    Variant("B", "B6", "no_ratio_90", scale_ratio_90=0.0),
    Variant("C", "C0", "current_huber", include_academic=True, include_dow=True, include_phase_dow_time_residual=True),
    Variant("C", "C1", "l2_0_1", l2_lambda=0.1),
    Variant("C", "C2", "l2_1_0", l2_lambda=1.0),
    Variant("C", "C3", "l2_10_0", l2_lambda=10.0),
    Variant("C", "C4", "cv_l2", cv_lambda=True),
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


def load_modeling() -> tuple[pd.DataFrame, pd.DataFrame]:
    modeling, holiday_df, _ = data_backend.load_modeling_dataset(
        source="auto",
        dump_path=DUMP_PATH,
        eval_extra_dir=EVAL_EXTRA_DIR,
    )
    return modeling, holiday_df


def split_defs(modeling: pd.DataFrame) -> list[tuple[str, pd.Timestamp, pd.Timestamp]]:
    max_ts = modeling["timestamp"].max()
    return [
        ("2025", pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")),
        ("2026", pd.Timestamp("2026-01-01"), max_ts + pd.Timedelta(days=1)),
    ]


def use_flags(horizon: int, variant: Variant) -> tuple[bool, bool, bool]:
    use_momentum = horizon <= acf.MOMENTUM_MAX_HORIZON_MIN
    use_recent_curve = horizon <= acf.RECENT_CURVE_MAX_HORIZON_MIN
    if horizon == 60 and variant.remove_recent_curve_60:
        use_recent_curve = False
    use_ratio_clip = horizon > acf.RECENT_CURVE_MAX_HORIZON_MIN
    return use_momentum, use_recent_curve, use_ratio_clip


def design_matrix(frame: pd.DataFrame, horizon: int, variant: Variant) -> np.ndarray:
    use_momentum, use_recent_curve, use_ratio_clip = use_flags(horizon, variant)
    x = acf.additive_design_matrix(frame, use_momentum, use_recent_curve, use_ratio_clip).copy()
    if not variant.include_academic:
        x[:, 2] = 0.0
    if not variant.include_dow:
        x[:, 3] = 0.0
    return x


def fit_l2_coeff(
    x: np.ndarray,
    y: np.ndarray,
    alpha: float,
    use_huber: bool,
    iterations: int = 8,
) -> np.ndarray:
    """Fit ridge on standardized non-intercept columns, then unscale coefficients."""
    active = np.ones(x.shape[1], dtype=bool)
    active[0] = True
    means = np.zeros(x.shape[1])
    scales = np.ones(x.shape[1])
    z = x.copy().astype(float)
    for j in range(1, x.shape[1]):
        col = x[:, j].astype(float)
        std = float(np.std(col))
        if std <= 1e-9:
            active[j] = False
            z[:, j] = 0.0
        else:
            means[j] = float(np.mean(col))
            scales[j] = std
            z[:, j] = (col - means[j]) / std

    cols = np.where(active)[0]
    z_active = z[:, cols]
    penalty = np.eye(len(cols)) * (alpha * len(y))
    penalty[0, 0] = 0.0

    def solve(weights: np.ndarray | None = None) -> np.ndarray:
        if weights is None:
            zw = z_active
            yw = y
        else:
            sw = np.sqrt(weights)
            zw = z_active * sw[:, None]
            yw = y * sw
        return np.linalg.solve(zw.T @ zw + penalty, zw.T @ yw)

    beta_z = solve()
    if use_huber:
        for _ in range(iterations):
            residual = y - z_active @ beta_z
            median = float(np.median(residual))
            mad = float(np.median(np.abs(residual - median)))
            delta = max(1.0, 1.345 * 1.4826 * mad)
            weights = np.minimum(1.0, delta / np.maximum(np.abs(residual), 1e-6))
            new_beta = solve(weights)
            if float(np.max(np.abs(new_beta - beta_z))) < 1e-6:
                beta_z = new_beta
                break
            beta_z = new_beta

    coeff = np.zeros(x.shape[1])
    for local_idx, col_idx in enumerate(cols):
        if col_idx == 0:
            coeff[0] = beta_z[local_idx]
        else:
            coeff[col_idx] = beta_z[local_idx] / scales[col_idx]
            coeff[0] -= means[col_idx] * beta_z[local_idx] / scales[col_idx]
    return coeff


def fit_coeff(
    x: np.ndarray,
    y: np.ndarray,
    use_huber: bool,
    l2_lambda: float | None,
) -> np.ndarray:
    if l2_lambda is not None and l2_lambda > 0:
        return fit_l2_coeff(x, y, l2_lambda, use_huber)
    return acf.fit_huber_coeff(x, y) if use_huber else acf.fit_lstsq_coeff(x, y)


def apply_post_fit_scaling(coeff: np.ndarray, horizon: int, variant: Variant) -> np.ndarray:
    out = coeff.copy()
    if horizon == 60 and variant.scale_recent_curve_60 is not None:
        out[6] *= variant.scale_recent_curve_60
        out[7] *= variant.scale_recent_curve_60
    if horizon == 90 and variant.scale_ratio_90 is not None:
        out[5] *= variant.scale_ratio_90
    return out


def choose_cv_lambda(
    train_group: pd.DataFrame,
    horizon: int,
    variant: Variant,
    use_huber: bool,
) -> float | None:
    ordered = train_group.sort_values("timestamp")
    if len(ordered) < 120:
        return None
    cut = int(len(ordered) * 0.8)
    inner_train = ordered.iloc[:cut].copy()
    inner_val = ordered.iloc[cut:].copy()
    if len(inner_train) < acf.MIN_OBS_FOR_MODEL or inner_val.empty:
        return None
    best: tuple[float, float | None] | None = None
    for alpha in (None, 0.1, 1.0, 10.0):
        x_train = design_matrix(inner_train, horizon, variant)
        y_train = inner_train["target_count"].to_numpy(dtype=float)
        coeff = fit_coeff(x_train, y_train, use_huber, alpha)
        coeff = apply_post_fit_scaling(coeff, horizon, variant)
        train_pred = np.maximum(x_train @ coeff, 0.0)
        holiday_beta = acf.fit_weekday_holiday_residual_beta(inner_train, train_pred)
        train_pred = acf.apply_weekday_holiday_residual(inner_train, train_pred, holiday_beta)
        betas = epd.fit_phase_dow_time_residual_betas(inner_train, train_pred)

        x_val = design_matrix(inner_val, horizon, variant)
        pred = np.maximum(x_val @ coeff, 0.0)
        pred = acf.apply_weekday_holiday_residual(inner_val, pred, holiday_beta)
        pred = epd.apply_residual_betas(inner_val, pred, epd.phase_dow_time_keys(inner_val), betas)
        y_val = inner_val["target_count"].to_numpy(dtype=float)
        denom = float(np.maximum(np.abs(y_val).sum(), 1.0))
        wape = float(np.abs(y_val - pred).sum() / denom)
        if best is None or wape < best[0]:
            best = (wape, alpha)
    return None if best is None else best[1]


def fit_predict_group(
    train_group: pd.DataFrame,
    test_group: pd.DataFrame,
    horizon: int,
    variant: Variant,
) -> tuple[np.ndarray, np.ndarray, float, dict[str, float], np.ndarray] | None:
    if len(train_group) < acf.MIN_OBS_FOR_MODEL:
        return None
    restaurant = str(train_group["restaurant"].iloc[0])
    use_huber = not (restaurant == acf.DORM_RESTAURANT and horizon <= 30)
    l2_lambda = choose_cv_lambda(train_group, horizon, variant, use_huber) if variant.cv_lambda else variant.l2_lambda

    x_train = design_matrix(train_group, horizon, variant)
    y_train = train_group["target_count"].to_numpy(dtype=float)
    coeff = fit_coeff(x_train, y_train, use_huber, l2_lambda)
    coeff = apply_post_fit_scaling(coeff, horizon, variant)
    train_pred = np.maximum(x_train @ coeff, 0.0)

    holiday_beta = acf.fit_weekday_holiday_residual_beta(train_group, train_pred)
    train_pred = acf.apply_weekday_holiday_residual(train_group, train_pred, holiday_beta)
    phase_dow_time_betas: dict[str, float] = {}
    if variant.include_phase_dow_time_residual:
        phase_dow_time_betas = epd.fit_phase_dow_time_residual_betas(train_group, train_pred)
        train_pred = epd.apply_residual_betas(
            train_group,
            train_pred,
            epd.phase_dow_time_keys(train_group),
            phase_dow_time_betas,
        )

    train_residual_p80 = float(np.quantile(y_train - train_pred, 0.8))

    x_test = design_matrix(test_group, horizon, variant)
    pred = np.maximum(x_test @ coeff, 0.0)
    pred = acf.apply_weekday_holiday_residual(test_group, pred, holiday_beta)
    if variant.include_phase_dow_time_residual:
        pred = epd.apply_residual_betas(
            test_group,
            pred,
            epd.phase_dow_time_keys(test_group),
            phase_dow_time_betas,
        )
    pred = np.maximum(pred, 0.0)
    q80_pred = np.maximum(pred + train_residual_p80, 0.0)
    return pred, q80_pred, train_residual_p80, phase_dow_time_betas, coeff


def prepare_frames(modeling: pd.DataFrame, holiday_df: pd.DataFrame) -> list[dict[str, object]]:
    prepared: list[dict[str, object]] = []
    min_ts = modeling["timestamp"].min()
    for test_period, test_start, test_end in split_defs(modeling):
        if test_end <= min_ts or test_start > modeling["timestamp"].max():
            continue
        train_raw = modeling[modeling["timestamp"] < test_start].copy()
        test_raw = modeling[
            (modeling["timestamp"] >= test_start) & (modeling["timestamp"] < test_end)
        ].copy()
        if len(train_raw) < 5000 or len(test_raw) < 100:
            continue
        periods = acf.build_initial_periods(train_raw)
        train = acf.add_period(train_raw, periods)
        test = acf.add_period(test_raw, periods)
        tables = acf.feature_tables(train)
        history_for_test = pd.concat([train, test], ignore_index=True)
        for horizon in HORIZONS:
            train_frame = acf.add_model_groups(
                acf.make_model_frame(train, tables, horizon, train, holiday_df)
            )
            test_frame = acf.add_model_groups(
                acf.make_model_frame(test, tables, horizon, history_for_test, holiday_df)
            )
            prepared.append(
                {
                    "test_period": test_period,
                    "horizon": horizon,
                    "train_frame": train_frame,
                    "test_frame": test_frame,
                }
            )
    return prepared


def predict_variant(prepared: list[dict[str, object]], variant: Variant) -> pd.DataFrame:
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
            result = fit_predict_group(train_group, test_group, horizon, variant)
            if result is None:
                continue
            pred, q80_pred, train_residual_p80, _, _ = result
            out = test_group[
                [
                    "restaurant",
                    "model_group",
                    "target_meal_period",
                    "academic_phase",
                    "target_timestamp",
                    "target_slot_min",
                    "dow",
                    "target_count",
                    "baseline_target",
                ]
            ].copy()
            out["variant"] = variant.name
            out["family"] = variant.family
            out["test_period"] = test_period
            out["horizon_min"] = horizon
            out["prediction"] = pred
            out["q80_prediction"] = q80_pred
            out["train_residual_p80"] = train_residual_p80
            rows.append(out)
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


def metric_values(y: np.ndarray, pred: np.ndarray, baseline: np.ndarray, q80: np.ndarray) -> dict[str, float]:
    err = y - pred
    base_err = y - baseline
    denom = float(np.maximum(np.abs(y).sum(), 1.0))
    baseline_mae = float(np.mean(np.abs(base_err))) if len(y) else np.nan
    mae = float(np.mean(np.abs(err))) if len(y) else np.nan
    q = 0.8
    qerr = y - q80
    pinball = np.maximum(q * qerr, (q - 1.0) * qerr)
    return {
        "observations": int(len(y)),
        "mae": mae,
        "wape": float(np.abs(err).sum() / denom),
        "baseline_mae": baseline_mae,
        "baseline_wape": float(np.abs(base_err).sum() / denom),
        "baseline_relative_mae": float(mae / baseline_mae) if baseline_mae > 0 else np.nan,
        "p80_pinball_loss": float(np.mean(pinball)) if len(pinball) else np.nan,
    }


def summarize_slice(df: pd.DataFrame, variant: Variant, slice_type: str, slice_value: str, sub: pd.DataFrame) -> dict[str, object] | None:
    if sub.empty:
        return None
    values = metric_values(
        sub["target_count"].to_numpy(dtype=float),
        sub["prediction"].to_numpy(dtype=float),
        sub["baseline_target"].to_numpy(dtype=float),
        sub["q80_prediction"].to_numpy(dtype=float),
    )
    return {
        "variant": variant.name,
        "family": variant.family,
        "slice_type": slice_type,
        "slice_value": slice_value,
        **values,
    }


def summarize_predictions(preds: pd.DataFrame, variant: Variant) -> pd.DataFrame:
    if preds.empty:
        return pd.DataFrame()
    work = preds.copy()
    work["target_month"] = work["target_timestamp"].dt.to_period("M").astype(str)
    work["restaurant_size"] = np.where(work["restaurant"].eq(acf.DORM_RESTAURANT), "small_student_dorm", "large_other")
    work["dow_label"] = work["dow"].map({0: "mon", 1: "tue", 2: "wed", 3: "thu", 4: "fri", 5: "sat", 6: "sun"})
    slot = work["target_slot_min"].astype(int)
    work["peak_time"] = np.select(
        [
            (slot >= 690) & (slot <= 780),
            (slot >= 1050) & (slot <= 1140),
        ],
        ["lunch_1130_1300", "dinner_1730_1900"],
        default="non_peak",
    )

    rows: list[dict[str, object]] = []
    rows.append(summarize_slice(work, variant, "overall", "all", work))
    rows.append(summarize_slice(work[work["horizon_min"].isin([60, 90])], variant, "long_horizon_60_90", "60_90", work[work["horizon_min"].isin([60, 90])]))
    for horizon, sub in work.groupby("horizon_min"):
        rows.append(summarize_slice(work, variant, "horizon", str(int(horizon)), sub))
    for (restaurant, meal), sub in work.groupby(["restaurant", "target_meal_period"]):
        rows.append(summarize_slice(work, variant, "restaurant_meal", f"{restaurant}|{meal}", sub))
    for dow_label, sub in work.groupby("dow_label"):
        rows.append(summarize_slice(work, variant, "dow", str(dow_label), sub))
    for dow_label in ("fri", "sat", "sun"):
        sub = work[work["dow_label"].eq(dow_label)]
        rows.append(summarize_slice(work, variant, "dow_focus_fri_sat_sun", dow_label, sub))
    sub_202603 = work[work["target_month"].eq("2026-03")]
    rows.append(summarize_slice(work, variant, "month_2026_03", "2026-03", sub_202603))
    for peak_name in ("lunch_1130_1300", "dinner_1730_1900"):
        rows.append(summarize_slice(work, variant, "peak_time", peak_name, work[work["peak_time"].eq(peak_name)]))
    for size_name, sub in work.groupby("restaurant_size"):
        rows.append(summarize_slice(work, variant, "restaurant_size", str(size_name), sub))
    return pd.DataFrame([row for row in rows if row is not None])


def validation_full_from_predictions(preds: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    if preds.empty:
        return pd.DataFrame()
    work = preds.copy()
    work["test_month"] = work["target_timestamp"].dt.to_period("M").astype(str)
    for (test_period, test_month, restaurant, model_group, meal, horizon), group in work.groupby(
        ["test_period", "test_month", "restaurant", "model_group", "target_meal_period", "horizon_min"]
    ):
        y = group["target_count"].to_numpy(dtype=float)
        for model_name, pred_col in [
            ("baseline_target_only", "baseline_target"),
            ("A4_current_final", "prediction"),
        ]:
            pred = group[pred_col].to_numpy(dtype=float)
            row = {
                "split": "test",
                "test_period": test_period,
                "test_month": test_month,
                "restaurant": restaurant,
                "model_group": model_group,
                "target_meal_period": meal,
                "horizon_min": int(horizon),
                "model": model_name,
                "observations": len(group),
            }
            row.update(acf.metrics(y, pred))
            denom = float(np.maximum(np.abs(y).sum(), 1.0))
            row["wape"] = float(np.abs(y - pred).sum() / denom)
            rows.append(row)
    return pd.DataFrame(rows)


def add_reference_deltas(summary: pd.DataFrame) -> pd.DataFrame:
    ref = summary[summary["variant"].eq(REFERENCE_VARIANT)][
        ["slice_type", "slice_value", "mae", "wape", "p80_pinball_loss"]
    ].rename(
        columns={
            "mae": "reference_mae",
            "wape": "reference_wape",
            "p80_pinball_loss": "reference_p80_pinball_loss",
        }
    )
    out = summary.merge(ref, on=["slice_type", "slice_value"], how="left")
    out["delta_mae_vs_A4"] = out["mae"] - out["reference_mae"]
    out["delta_wape_vs_A4"] = out["wape"] - out["reference_wape"]
    out["delta_wape_pct_vs_A4"] = out["delta_wape_vs_A4"] / out["reference_wape"].replace(0, np.nan)
    out["delta_p80_pinball_vs_A4"] = out["p80_pinball_loss"] - out["reference_p80_pinball_loss"]
    return out


def choose_winner(summary: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    overall = summary[(summary["slice_type"].eq("overall")) & (summary["slice_value"].eq("all"))].copy()
    long_h = summary[(summary["slice_type"].eq("long_horizon_60_90")) & (summary["slice_value"].eq("60_90"))][
        ["variant", "wape", "delta_wape_pct_vs_A4"]
    ].rename(columns={"wape": "long_wape", "delta_wape_pct_vs_A4": "long_delta_pct"})
    march = summary[(summary["slice_type"].eq("month_2026_03")) & (summary["slice_value"].eq("2026-03"))][
        ["variant", "wape", "delta_wape_pct_vs_A4"]
    ].rename(columns={"wape": "march_2026_wape", "delta_wape_pct_vs_A4": "march_delta_pct"})
    focus = summary[summary["slice_type"].eq("dow_focus_fri_sat_sun")]
    focus_max = (
        focus.groupby("variant")["delta_wape_pct_vs_A4"]
        .max()
        .rename("max_fri_sat_sun_delta_pct")
        .reset_index()
    )
    decision = overall.merge(long_h, on="variant", how="left").merge(march, on="variant", how="left").merge(focus_max, on="variant", how="left")
    decision["passes_overall"] = decision["delta_wape_vs_A4"] < 0
    decision["passes_long"] = decision["long_delta_pct"] < 0
    decision["passes_fri_sat_sun"] = decision["max_fri_sat_sun_delta_pct"].fillna(0) <= 0.02
    decision["passes_2026_03"] = decision["march_delta_pct"].fillna(0) <= 0
    decision["passes_first_four"] = (
        decision["passes_overall"]
        & decision["passes_long"]
        & decision["passes_fri_sat_sun"]
        & decision["passes_2026_03"]
    )
    candidates = decision[decision["passes_first_four"]].sort_values("wape")
    if candidates.empty:
        best = decision.sort_values("wape").iloc[0]
        ref = decision[decision["variant"].eq(REFERENCE_VARIANT)].iloc[0]
        if abs(float(best["delta_wape_pct_vs_A4"])) < 0.01:
            winner = REFERENCE_VARIANT
        else:
            winner = str(best["variant"])
    else:
        winner = str(candidates.iloc[0]["variant"])
    return winner, decision.sort_values("wape")


def md_table(df: pd.DataFrame, max_rows: int = 60) -> str:
    if df.empty:
        return "_None_"
    sub = df.head(max_rows).copy()
    cols = list(sub.columns)
    lines = ["| " + " | ".join(cols) + " |", "| " + " | ".join(["---"] * len(cols)) + " |"]
    for _, row in sub.iterrows():
        lines.append("| " + " | ".join(str(row[col]) for col in cols) + " |")
    return "\n".join(lines)


def write_summary_md(summary: pd.DataFrame, decision: pd.DataFrame, winner: str, old_vs_full: pd.DataFrame) -> None:
    overall = summary[(summary["slice_type"].eq("overall")) & (summary["slice_value"].eq("all"))].sort_values("wape")
    long_rows = summary[summary["slice_type"].eq("long_horizon_60_90")].sort_values("wape")
    focus = summary[summary["slice_type"].eq("dow_focus_fri_sat_sun")]
    lines = [
        "# Formula Experiment Summary",
        "",
        "This is an independent experiment output. Main model scripts, playground data, peak charts, and final HTML were not updated.",
        "",
        f"- Seed: `{RANDOM_SEED}`",
        f"- Reference variant: `{REFERENCE_VARIANT}`",
        f"- Recommended winning formula: `{winner}`",
        "",
        "## Phase 0",
        "",
        "Existing `validation_metrics.csv` does not include the phase x day-of-week x coarse-time residual. `validation_metrics_full.csv` was regenerated with the full three-stage pipeline and is used as the experiment baseline.",
        "",
        md_table(old_vs_full.reset_index()),
        "",
        "## Overall Ranking",
        "",
        md_table(overall[["variant", "family", "observations", "mae", "wape", "baseline_relative_mae", "delta_wape_pct_vs_A4"]].round(5), 20),
        "",
        "## Long Horizon Ranking",
        "",
        md_table(long_rows[["variant", "mae", "wape", "delta_wape_pct_vs_A4"]].round(5), 20),
        "",
        "## Friday/Saturday/Sunday Check",
        "",
        md_table(focus[["variant", "slice_value", "wape", "delta_wape_pct_vs_A4"]].sort_values(["variant", "slice_value"]).round(5), 80),
        "",
        "## Decision Table",
        "",
        md_table(decision[[
            "variant",
            "wape",
            "delta_wape_pct_vs_A4",
            "long_wape",
            "long_delta_pct",
            "max_fri_sat_sun_delta_pct",
            "march_2026_wape",
            "march_delta_pct",
            "passes_first_four",
        ]].round(5), 40),
        "",
        "## Formula Notes",
        "",
        "- A variants toggle only date-operation terms; current/recent/momentum structure is otherwise preserved.",
        "- B variants keep A4 and shrink/remove selected 60/90 minute current-state effects.",
        "- C variants keep A4 and add L2 regularization on standardized non-intercept columns.",
        "- p80 pinball uses each model group's train residual p80 added to the point prediction.",
        "",
        "## Main-Result Gate",
        "",
        "No main output was modified. Apply the winner only after an explicit user command.",
        "",
    ]
    SUMMARY_MD_PATH.write_text("\n".join(lines), encoding="utf-8")


def old_vs_full_table(validation_full: pd.DataFrame) -> pd.DataFrame:
    old = pd.read_csv(OUT_DIR / "validation_metrics.csv")
    old = old[old["model"].eq("additive_formula")]
    old_w = old.groupby("horizon_min").apply(lambda g: np.average(g["mae"], weights=g["observations"]))
    full = validation_full[validation_full["model"].eq("A4_current_final")]
    full_w = full.groupby("horizon_min").apply(lambda g: np.average(g["mae"], weights=g["observations"]))
    out = pd.DataFrame({"old_additive_mae": old_w, "full_3stage_mae": full_w})
    out["delta_mae"] = out["full_3stage_mae"] - out["old_additive_mae"]
    return out.round(4)


def main() -> None:
    EXP_DIR.mkdir(parents=True, exist_ok=True)
    (EXP_DIR / "run_config.json").write_text(
        json.dumps(
            {
                "seed": RANDOM_SEED,
                "reference_variant": REFERENCE_VARIANT,
                "variants": [variant.__dict__ | {"name": variant.name} for variant in VARIANTS],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    modeling, holiday_df = load_modeling()
    prepared = prepare_frames(modeling, holiday_df)

    all_metric_rows: list[pd.DataFrame] = []
    validation_full: pd.DataFrame | None = None
    for variant in VARIANTS:
        print(f"[variant={variant.name}] predicting and scoring...")
        preds = predict_variant(prepared, variant)
        metrics_df = summarize_predictions(preds, variant)
        metrics_path = EXP_DIR / f"{variant.family}_{variant.name}_metrics.csv"
        metrics_df.to_csv(metrics_path, index=False)
        all_metric_rows.append(metrics_df)
        if variant.name == REFERENCE_VARIANT:
            validation_full = validation_full_from_predictions(preds)
            validation_full.to_csv(VALIDATION_FULL_PATH, index=False)

    summary = pd.concat(all_metric_rows, ignore_index=True)
    summary = add_reference_deltas(summary)
    summary.to_csv(SUMMARY_MATRIX_PATH, index=False)

    assert validation_full is not None
    old_vs_full = old_vs_full_table(validation_full)
    winner, decision = choose_winner(summary)
    decision.to_csv(EXP_DIR / "decision_table.csv", index=False)
    write_summary_md(summary, decision, winner, old_vs_full)

    print(f"Wrote {VALIDATION_FULL_PATH}")
    print(f"Wrote {SUMMARY_MATRIX_PATH}")
    print(f"Wrote {SUMMARY_MD_PATH}")
    print(f"Recommended winner: {winner}")
    print("\nPhase 0 MAE change:")
    print(old_vs_full.to_string())
    print("\nTop overall variants:")
    print(
        summary[summary["slice_type"].eq("overall")]
        .sort_values("wape")[["variant", "mae", "wape", "delta_wape_pct_vs_A4"]]
        .head(8)
        .to_string(index=False)
    )


if __name__ == "__main__":
    main()
