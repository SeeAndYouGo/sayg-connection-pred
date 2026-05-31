#!/usr/bin/env python3
"""Export data for the interactive prediction playground embedded in the onepager HTML."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    from . import analyze_congestion_formula as acf
except ImportError:
    sys.path.append(str(Path(__file__).resolve().parent))
    import analyze_congestion_formula as acf  # noqa: E402


DUMP_PATH = Path("seeandyougo_dump.sql")
OUT_PATH = Path("analysis_outputs/playground_data.json")
DATE_MIN = pd.Timestamp("2025-01-01")
DATE_MAX = pd.Timestamp("2027-01-01")
HORIZONS = [10, 20, 30, 60]
TARGET_DOW_RESIDUALS = tuple(range(7))
MIN_PHASE_DOW_TIME_RESIDUAL_OBS = 10
DOW_RESIDUAL_BETA_CLIP = 1.0
DOW_RESIDUAL_SHRINK_K = 10.0
DOW_RESIDUAL_FULL_STRENGTH_DOWS = (5, 6)


def round_f(v, dp: int = 4):
    if v is None:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    return round(float(v), dp)


def target_time_bin(slot_min: int) -> str:
    if 420 <= slot_min < 600:
        if slot_min < 480:
            return "breakfast_early"
        if slot_min < 540:
            return "breakfast_mid"
        return "breakfast_late"
    if 600 <= slot_min < 900:
        if slot_min < 690:
            return "lunch_early"
        if slot_min < 750:
            return "lunch_peak"
        return "lunch_late"
    if 900 <= slot_min < 1260:
        if slot_min < 1020:
            return "dinner_early"
        if slot_min < 1110:
            return "dinner_peak"
        return "dinner_late"
    return "other"


def phase_dow_time_keys(frame: pd.DataFrame) -> np.ndarray:
    return (
        frame["dow"].astype(int).astype(str)
        + "_"
        + frame["academic_phase"].astype(str)
        + "_"
        + frame["target_slot_min"].astype(int).map(target_time_bin)
    ).to_numpy()


def fit_residual_betas(
    frame: pd.DataFrame,
    base_pred: np.ndarray,
    keys: np.ndarray,
    min_obs: int,
    shrink_k: float = DOW_RESIDUAL_SHRINK_K,
) -> dict[str, float]:
    residual = frame["target_count"].to_numpy(dtype=float) - base_pred
    baseline = frame["baseline_target"].to_numpy(dtype=float)
    dows = frame["dow"].astype(int).to_numpy()
    betas: dict[str, float] = {}
    for key in sorted(set(keys)):
        if key.endswith("_other"):
            continue
        mask = keys == key
        if not np.isin(dows[mask], TARGET_DOW_RESIDUALS).all():
            continue
        n = int(mask.sum())
        if n < min_obs:
            continue
        denom = float(np.dot(baseline[mask], baseline[mask]))
        if denom <= 0:
            continue
        beta = float(np.dot(baseline[mask], residual[mask]) / denom)
        dow = int(dows[mask][0])
        effective_shrink_k = 0.0 if dow in DOW_RESIDUAL_FULL_STRENGTH_DOWS else shrink_k
        if effective_shrink_k > 0:
            beta *= n / (n + effective_shrink_k)
        betas[key] = float(
            np.clip(beta, -DOW_RESIDUAL_BETA_CLIP, DOW_RESIDUAL_BETA_CLIP)
        )
    return betas


def fit_phase_dow_time_residual_betas(
    frame: pd.DataFrame, base_pred: np.ndarray
) -> dict[str, float]:
    """Fit residual correction by academic phase, day of week, and coarse target-time bin."""
    return fit_residual_betas(
        frame, base_pred, phase_dow_time_keys(frame), MIN_PHASE_DOW_TIME_RESIDUAL_OBS
    )


def apply_residual_betas(
    frame: pd.DataFrame, base_pred: np.ndarray, keys: np.ndarray, betas: dict[str, float]
) -> np.ndarray:
    pred = base_pred.copy()
    baseline = frame["baseline_target"].to_numpy(dtype=float)
    for key, beta in betas.items():
        mask = keys == key
        pred[mask] += float(beta) * baseline[mask]
    return pred


def main() -> None:
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    sql_text = DUMP_PATH.read_text(encoding="utf-8")
    holiday_df = acf.load_holidays(sql_text)
    raw = acf.load_congestion(DUMP_PATH)
    clean, _, _, _ = acf.clean_congestion(raw)
    modeling = clean[~clean["is_missing_suspect_day"]].copy()
    modeling = acf.add_academic_phase(modeling)

    periods = acf.build_initial_periods(modeling)
    modeling_p = acf.add_period(modeling, periods)
    tables = acf.feature_tables(modeling_p)
    baseline_df = tables["baseline"]
    academic_factor_df = tables["academic_factor"]
    dow_table = acf.latest_dow_recent_table(modeling_p, baseline_df)

    coefficients: dict[tuple, list[float]] = {}
    holiday_betas: dict[tuple, float] = {}
    phase_dow_time_residual_betas: dict[tuple, dict[str, float]] = {}
    for horizon in HORIZONS:
        use_momentum = horizon <= acf.MOMENTUM_MAX_HORIZON_MIN
        use_recent_curve = horizon <= acf.RECENT_CURVE_MAX_HORIZON_MIN
        use_ratio_clip = horizon > acf.RECENT_CURVE_MAX_HORIZON_MIN
        frame = acf.add_model_groups(
            acf.make_model_frame(
                modeling_p, tables, horizon, modeling_p, holiday_df
            )
        )
        for model_group, group in frame.groupby("model_group"):
            restaurant = str(group["restaurant"].iloc[0])
            meal_period = str(group["target_meal_period"].iloc[0])
            if meal_period not in ("breakfast", "lunch", "dinner"):
                continue
            use_huber = not (restaurant == acf.DORM_RESTAURANT and horizon <= 30)
            add_coeff, add_train_pred = acf.fit_additive_formula(
                group, use_momentum, use_recent_curve, use_ratio_clip, use_huber
            )
            if add_coeff is None or add_train_pred is None:
                continue
            beta = acf.fit_weekday_holiday_residual_beta(group, add_train_pred)
            train_pred_with_holiday = acf.apply_weekday_holiday_residual(
                group, add_train_pred, beta
            )
            phase_dow_time_betas = fit_phase_dow_time_residual_betas(
                group, train_pred_with_holiday
            )
            coefficients[(restaurant, meal_period, horizon)] = [
                round_f(v, 6) for v in add_coeff
            ]
            holiday_betas[(restaurant, meal_period, horizon)] = round_f(beta, 6)
            phase_dow_time_residual_betas[(restaurant, meal_period, horizon)] = {
                k: round_f(v, 6) for k, v in phase_dow_time_betas.items()
            }
        print(f"[horizon={horizon}] fitted {len([k for k in coefficients if k[2] == horizon])} groups")

    # Filter to 2025-2026 data for per-day slots
    mask = (modeling_p["timestamp"] >= DATE_MIN) & (modeling_p["timestamp"] < DATE_MAX)
    sub_all = modeling_p[mask].copy()
    sub_all["date"] = sub_all["timestamp"].dt.strftime("%Y-%m-%d")
    sub_all["slot_int"] = sub_all["slot_min"].astype(int)
    sub_all["dow"] = sub_all["timestamp"].dt.dayofweek.astype(int)

    holidays_by_date: dict[str, bool] = {}
    if not holiday_df.empty:
        for _, row in holiday_df.iterrows():
            d = pd.Timestamp(row["date"]).strftime("%Y-%m-%d")
            holidays_by_date[d] = bool(row["is_holiday"])

    restaurants_out: dict[str, dict] = {}
    for restaurant in sorted(sub_all["restaurant"].unique()):
        r_sub = sub_all[sub_all["restaurant"] == restaurant].sort_values("timestamp")

        r_baseline = baseline_df[baseline_df["restaurant"] == restaurant]
        baseline_map = {
            str(int(row["slot_min"])): round_f(row["baseline_count"], 3)
            for _, row in r_baseline.iterrows()
        }

        r_dow = dow_table[dow_table["restaurant"] == restaurant]
        dow_adjust_map: dict[str, float] = {}
        for _, row in r_dow.iterrows():
            dow = int(row["dow"])
            slot = int(row["slot_min"])
            factor = round_f(row["dow_adjust"], 4)
            dow_adjust_map[f"{dow}_{slot}"] = factor if factor is not None else 1.0

        r_academic = academic_factor_df[academic_factor_df["restaurant"] == restaurant]
        academic_map = {
            str(row["academic_phase"]): round_f(row["academic_factor"], 4)
            for _, row in r_academic.iterrows()
        }

        coef_map: dict[str, list[float]] = {}
        beta_map: dict[str, float] = {}
        phase_dow_time_beta_map: dict[str, dict[str, float]] = {}
        for (r, mp, h), vec in coefficients.items():
            if r == restaurant:
                coef_map[f"{mp}_{h}"] = vec
        for (r, mp, h), b in holiday_betas.items():
            if r == restaurant:
                beta_map[f"{mp}_{h}"] = b
        for (r, mp, h), betas in phase_dow_time_residual_betas.items():
            if r == restaurant:
                phase_dow_time_beta_map[f"{mp}_{h}"] = betas

        days: dict[str, dict] = {}
        for date, day_group in r_sub.groupby("date"):
            first = day_group.iloc[0]
            dow = int(first["dow"])
            phase = str(first["academic_phase"]) if pd.notna(first["academic_phase"]) else ""
            is_holiday = holidays_by_date.get(date, False)
            weekday_holiday = bool(is_holiday and dow < 5)
            slots = {
                str(int(row["slot_int"])): round_f(row["connected"], 1)
                for _, row in day_group.iterrows()
            }
            days[date] = {
                "dow": dow,
                "phase": phase,
                "holiday": is_holiday,
                "weekday_holiday": weekday_holiday,
                "slots": slots,
            }

        restaurants_out[restaurant] = {
            "baseline": baseline_map,
            "dow_adjust": dow_adjust_map,
            "academic_factor": academic_map,
            "coefficients": coef_map,
            "holiday_beta": beta_map,
            "phase_dow_time_residual_beta": phase_dow_time_beta_map,
            "days": days,
        }

    output = {
        "constants": {
            "horizons": HORIZONS,
            "momentum_max_horizon": acf.MOMENTUM_MAX_HORIZON_MIN,
            "recent_curve_max_horizon": acf.RECENT_CURVE_MAX_HORIZON_MIN,
            "ratio_clip_min": acf.LONG_HORIZON_RATIO_CLIP_MIN,
            "ratio_clip_max": acf.LONG_HORIZON_RATIO_CLIP_MAX,
            "ratio_baseline_floor": acf.RATIO_BASELINE_FLOOR,
            "recent_state_offsets": list(
                range(0, acf.RECENT_STATE_MINUTES + 1, acf.RECENT_STATE_STEP_MINUTES)
            ),
            "momentum_lag_min": 15,
            "phase_dow_time_residual_dows": list(TARGET_DOW_RESIDUALS),
            "min_phase_dow_time_residual_obs": MIN_PHASE_DOW_TIME_RESIDUAL_OBS,
            "dow_residual_beta_clip": DOW_RESIDUAL_BETA_CLIP,
            "dow_residual_shrink_k": DOW_RESIDUAL_SHRINK_K,
            "dow_residual_full_strength_dows": list(DOW_RESIDUAL_FULL_STRENGTH_DOWS),
        },
        "restaurants": restaurants_out,
    }

    OUT_PATH.write_text(
        json.dumps(output, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    size_mb = OUT_PATH.stat().st_size / 1024 / 1024
    print(f"Wrote {OUT_PATH}: {size_mb:.2f} MB")

    # Quick summary
    for name, data in restaurants_out.items():
        days_count = len(data["days"])
        coef_count = len(data["coefficients"])
        print(f"  {name}: {days_count} days, {coef_count} coefficient sets")


if __name__ == "__main__":
    main()
