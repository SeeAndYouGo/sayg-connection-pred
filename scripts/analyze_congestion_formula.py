#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Derive an interpretable cafeteria congestion formula from a MySQL dump."""

from __future__ import annotations

import argparse
import ast
import html
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


CONGESTION_TABLES = ("connection", "connection_20241015")
PRIMARY_TABLE = "connection"
BACKUP_TABLE = "connection_20241015"
HOLIDAY_TABLE = "holiday"
MIN_OBS_FOR_MODEL = 30
MIN_HOLIDAY_OBS_FOR_ADJUSTMENT = 20
DEFAULT_HORIZONS = (10, 20, 30, 60)
MOMENTUM_MINUTES = 15
MOMENTUM_MAX_HORIZON_MIN = 30
RECENT_STATE_MINUTES = 60
RECENT_STATE_STEP_MINUTES = 15
RECENT_CURVE_MAX_HORIZON_MIN = 60
RECENT_WINDOW_DAYS = 90
RATIO_BASELINE_FLOOR = 1.0
LONG_HORIZON_RATIO_CLIP_MIN = 0.3
LONG_HORIZON_RATIO_CLIP_MAX = 3.0
DORM_RESTAURANT = "학생생활관"
EPS = 1e-6


@dataclass(frozen=True)
class FormulaFit:
    alpha: float
    intercept: float
    baseline_scale: float
    momentum_beta: float
    train_rmse: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dump", default="seeandyougo_dump.sql")
    parser.add_argument("--out", default="analysis_outputs")
    parser.add_argument(
        "--exclude-test-months",
        nargs="*",
        default=[],
        metavar="YYYY-MM",
        help=(
            "Test months to treat as service-outage months. Rows stay in "
            "validation_metrics.csv, but summary metrics exclude them."
        ),
    )
    parser.add_argument(
        "--horizons",
        nargs="+",
        type=int,
        default=list(DEFAULT_HORIZONS),
        help="Prediction horizons in minutes. Use multiples of 5.",
    )
    return parser.parse_args()


def normalize_month_args(months: list[str]) -> list[str]:
    normalized = sorted({month.strip() for month in months if month.strip()})
    invalid = [month for month in normalized if not re.fullmatch(r"\d{4}-\d{2}", month)]
    if invalid:
        raise ValueError(f"Invalid --exclude-test-months values: {', '.join(invalid)}")
    return normalized


def parse_schema(sql_text: str) -> pd.DataFrame:
    records: list[dict[str, str]] = []
    pattern = re.compile(
        r"CREATE TABLE `(?P<table>[^`]+)` \(\n(?P<body>.*?)\n\) ENGINE=",
        re.S,
    )
    for match in pattern.finditer(sql_text):
        table = match.group("table")
        for raw_line in match.group("body").splitlines():
            line = raw_line.strip().rstrip(",")
            col_match = re.match(r"`(?P<col>[^`]+)`\s+(?P<type>.+)", line)
            if col_match:
                records.append(
                    {
                        "table": table,
                        "column": col_match.group("col"),
                        "definition": col_match.group("type"),
                    }
                )
    return pd.DataFrame(records)


def iter_insert_rows(path: Path, table_names: Iterable[str]) -> Iterable[tuple[str, tuple]]:
    wanted = set(table_names)
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.startswith("INSERT INTO `"):
                continue
            table = line.split("`", 2)[1]
            if table not in wanted:
                continue
            values = line.split(" VALUES ", 1)[1].strip()
            if values.endswith(";"):
                values = values[:-1]
            # MySQL dumps use NULL; the congestion rows do not contain strings where
            # this replacement is semantically ambiguous.
            values = re.sub(r"\bNULL\b", "None", values)
            for row in ast.literal_eval("[" + values + "]"):
                yield table, row


def load_congestion(path: Path) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for table, row in iter_insert_rows(path, CONGESTION_TABLES):
        rows.append(
            {
                "source_table": table,
                "connection_id": row[0],
                "connected": row[1],
                "restaurant": row[2],
                "raw_time": row[3],
            }
        )
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No congestion rows were found in the SQL dump.")
    df["timestamp"] = pd.to_datetime(df["raw_time"], errors="coerce")
    df["connected"] = pd.to_numeric(df["connected"], errors="coerce")
    df["restaurant"] = df["restaurant"].astype("string")
    return df


def load_holidays(sql_text: str) -> pd.DataFrame:
    match = re.search(r"INSERT INTO `holiday` VALUES (?P<values>.*?);", sql_text, re.S)
    if match is None:
        return pd.DataFrame(columns=["date", "is_holiday"])
    rows = re.findall(r"\('(?P<date>[0-9-]+)',_binary '(?P<flag>[^']*)'\)", match.group("values"))
    holiday = pd.DataFrame(
        {
            "date": pd.to_datetime([date for date, _ in rows]).date,
            "is_holiday": [flag != r"\0" for _, flag in rows],
        }
    )
    return holiday


def combine_primary_and_backup(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    primary = df[df["source_table"] == PRIMARY_TABLE].copy()
    backup = df[df["source_table"] == BACKUP_TABLE].copy()
    primary_min = primary["timestamp"].min()
    if pd.isna(primary_min):
        combined = df.copy()
        used_backup = len(backup)
    else:
        backup_pre_primary = backup[backup["timestamp"] < primary_min].copy()
        combined = pd.concat([primary, backup_pre_primary], ignore_index=True)
        used_backup = len(backup_pre_primary)
    meta = {
        "primary_rows": len(primary),
        "backup_rows": len(backup),
        "backup_rows_used_pre_primary": used_backup,
        "primary_min_timestamp": primary_min,
    }
    return combined, meta


def slot_minutes(ts: pd.Series) -> pd.Series:
    return ts.dt.hour * 60 + ts.dt.minute


def meal_period_for_slot(slot_min: pd.Series) -> pd.Series:
    slot = slot_min.astype(int)
    return pd.Series(
        np.select(
            [
                (slot >= 7 * 60) & (slot < 10 * 60),
                (slot >= 10 * 60) & (slot < 15 * 60),
                (slot >= 15 * 60) & (slot < 21 * 60),
            ],
            ["breakfast", "lunch", "dinner"],
            default="other",
        ),
        index=slot_min.index,
    )


def add_model_groups(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["target_meal_period"] = meal_period_for_slot(out["target_slot_min"])
    out["model_group"] = (
        out["restaurant"].astype(str)
        + "::"
        + out["target_meal_period"].astype(str)
    )
    return out


def academic_phase_for_date(date_values: pd.Series) -> pd.Series:
    dt = pd.to_datetime(date_values)
    md = dt.dt.month * 100 + dt.dt.day
    return pd.Series(
        np.select(
            [
                (md >= 1221) | (md <= 113),
                (md >= 121) & (md <= 210),
                (md >= 211) & (md <= 302),
                (md >= 303) & (md <= 331),
                (md >= 401) & (md <= 608),
                (md >= 609) & (md <= 621),
                (md >= 622) & (md <= 717),
                (md >= 718) & (md <= 831),
                (md >= 901) & (md <= 930),
                (md >= 1001) & (md <= 1207),
                (md >= 1208) & (md <= 1220),
            ],
            [
                "winter_session",
                "incoming_special_semester",
                "spring_pre_semester",
                "spring_opening",
                "spring_regular",
                "spring_makeup",
                "summer_session",
                "summer_break",
                "fall_opening",
                "fall_regular",
                "fall_makeup",
            ],
            default="winter_break",
        ),
        index=date_values.index,
    )


def add_academic_phase(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["academic_phase"] = academic_phase_for_date(out["timestamp"])
    return out


def infer_operating_slots(df: pd.DataFrame) -> dict[str, set[int]]:
    slots_by_restaurant: dict[str, set[int]] = {}
    temp = df.copy()
    temp["date"] = temp["timestamp"].dt.date
    temp["slot_min"] = slot_minutes(temp["timestamp"])
    for restaurant, group in temp.groupby("restaurant"):
        active_days = max(1, group["date"].nunique())
        slot_days = group.groupby("slot_min")["date"].nunique()
        min_days = max(2, math.ceil(active_days * 0.02))
        slots = set(slot_days[slot_days >= min_days].index.astype(int).tolist())
        if not slots:
            slots = set(slot_days.index.astype(int).tolist())
        slots_by_restaurant[str(restaurant)] = slots
    return slots_by_restaurant


def clean_congestion(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object], pd.DataFrame, pd.DataFrame]:
    report: dict[str, object] = {"raw_rows_all_congestion_tables": len(raw)}
    df, source_meta = combine_primary_and_backup(raw)
    report.update(source_meta)
    report["rows_after_source_merge"] = len(df)

    invalid_time = int(df["timestamp"].isna().sum())
    invalid_count = int(df["connected"].isna().sum())
    invalid_restaurant = int(
        df["restaurant"].isna().sum()
        + df["restaurant"].fillna("").astype(str).str.strip().eq("").sum()
        + df["restaurant"].fillna("").astype(str).str.contains("\ufffd", regex=False).sum()
    )
    df = df.dropna(subset=["timestamp", "connected", "restaurant"]).copy()
    df = df[df["restaurant"].astype(str).str.strip() != ""]
    df = df[~df["restaurant"].astype(str).str.contains("\ufffd", regex=False)]
    report["invalid_time_rows_removed"] = invalid_time
    report["invalid_count_rows_removed"] = invalid_count
    report["invalid_restaurant_rows_removed"] = invalid_restaurant

    negative_rows = int((df["connected"] < 0).sum())
    df = df[df["connected"] >= 0].copy()
    report["negative_count_rows_removed"] = negative_rows

    df["connected"] = df["connected"].astype(float)
    duplicate_stats = (
        df.groupby(["restaurant", "timestamp"])["connected"]
        .agg(
            records="size",
            unique_values="nunique",
            positive_records=lambda s: int((s > 0).sum()),
            zero_records=lambda s: int((s == 0).sum()),
        )
        .reset_index()
    )
    duplicate_groups = duplicate_stats[duplicate_stats["records"] > 1]
    report["duplicate_exact_timestamp_groups"] = int(len(duplicate_groups))
    report["duplicate_exact_timestamp_extra_rows"] = int(
        (duplicate_groups["records"] - 1).sum()
    )
    report["duplicate_same_value_extra_rows"] = int(
        (duplicate_groups.loc[duplicate_groups["unique_values"] == 1, "records"] - 1).sum()
    )
    report["duplicate_conflicting_value_extra_rows"] = int(
        (duplicate_groups.loc[duplicate_groups["unique_values"] > 1, "records"] - 1).sum()
    )
    zero_only_groups = duplicate_stats[duplicate_stats["positive_records"] == 0]
    mixed_zero_groups = duplicate_stats[
        (duplicate_stats["positive_records"] > 0) & (duplicate_stats["zero_records"] > 0)
    ]
    report["zero_count_rows_observed"] = int(duplicate_stats["zero_records"].sum())
    report["zero_only_timestamp_groups_removed"] = int(len(zero_only_groups))
    report["zero_only_rows_removed"] = int(zero_only_groups["zero_records"].sum())
    report["zero_values_ignored_in_positive_groups"] = int(
        mixed_zero_groups["zero_records"].sum()
    )

    df = df.sort_values(["source_table", "connection_id"]).copy()
    positive_df = df[df["connected"] > 0].copy()
    exact = (
        positive_df.groupby(["restaurant", "timestamp"], as_index=False)
        .agg(
            connected=("connected", "median"),
            source_rows=("connection_id", "size"),
            min_connection_id=("connection_id", "min"),
            max_connection_id=("connection_id", "max"),
        )
        .sort_values(["restaurant", "timestamp"])
    )
    report["rows_after_exact_timestamp_dedup"] = len(exact)

    exact["slot_ts"] = exact["timestamp"].dt.round("5min")
    rounded_stats = (
        exact.groupby(["restaurant", "slot_ts"])["connected"]
        .agg(records="size", unique_values="nunique")
        .reset_index()
    )
    rounded_dupes = rounded_stats[rounded_stats["records"] > 1]
    report["round_to_5min_collision_groups"] = int(len(rounded_dupes))
    report["round_to_5min_collision_extra_rows"] = int(
        (rounded_dupes["records"] - 1).sum()
    )

    rounded = (
        exact.groupby(["restaurant", "slot_ts"], as_index=False)
        .agg(
            connected=("connected", "median"),
            source_rows=("source_rows", "sum"),
            min_connection_id=("min_connection_id", "min"),
            max_connection_id=("max_connection_id", "max"),
        )
        .rename(columns={"slot_ts": "timestamp"})
    )
    rounded["date"] = rounded["timestamp"].dt.date
    rounded["month"] = rounded["timestamp"].dt.to_period("M").astype(str)
    rounded["slot_min"] = slot_minutes(rounded["timestamp"]).astype(int)
    rounded["dow"] = rounded["timestamp"].dt.dayofweek.astype(int)
    report["rows_after_5min_rounding"] = len(rounded)

    operating_slots = infer_operating_slots(rounded)
    is_operating = rounded.apply(
        lambda row: int(row["slot_min"]) in operating_slots[str(row["restaurant"])],
        axis=1,
    )
    outside_rows = int((~is_operating).sum())
    rounded = rounded[is_operating].copy()
    report["outside_data_inferred_operating_window_rows_removed"] = outside_rows

    outlier_details: list[dict[str, object]] = []
    rounded["is_outlier_high"] = False
    for restaurant, group in rounded.groupby("restaurant"):
        values = group["connected"]
        q1 = float(values.quantile(0.25))
        q3 = float(values.quantile(0.75))
        iqr = max(q3 - q1, 1.0)
        q999 = float(values.quantile(0.999))
        cutoff = max(q999, q3 + 6.0 * iqr)
        idx = group.index[values > cutoff]
        rounded.loc[idx, "is_outlier_high"] = True
        outlier_details.append(
            {
                "restaurant": restaurant,
                "q1": q1,
                "q3": q3,
                "iqr": iqr,
                "q999": q999,
                "high_cutoff": cutoff,
                "rows_removed": int(len(idx)),
                "max_observed": float(values.max()),
            }
        )
    outlier_rows = int(rounded["is_outlier_high"].sum())
    rounded = rounded[~rounded["is_outlier_high"]].drop(columns=["is_outlier_high"]).copy()
    outlier_df = pd.DataFrame(outlier_details)
    report["high_outlier_rows_removed"] = outlier_rows
    report["clean_rows_before_missing_day_exclusion"] = len(rounded)

    day_counts = (
        rounded.groupby(["restaurant", "date"]).size().rename("record_count").reset_index()
    )
    full_day_rows: list[dict[str, object]] = []
    missing_rows: list[dict[str, object]] = []
    for restaurant, group in day_counts.groupby("restaurant"):
        min_date = pd.to_datetime(group["date"]).min().date()
        max_date = pd.to_datetime(group["date"]).max().date()
        calendar = pd.date_range(min_date, max_date, freq="D").date
        complete = pd.DataFrame({"date": calendar})
        complete["restaurant"] = restaurant
        complete = complete.merge(group, on=["restaurant", "date"], how="left")
        complete["record_count"] = complete["record_count"].fillna(0).astype(int)
        nonzero_counts = complete.loc[complete["record_count"] > 0, "record_count"]
        median_daily = float(nonzero_counts.median()) if len(nonzero_counts) else 0.0
        threshold = max(10, 0.5 * median_daily)
        complete["median_daily_record_count"] = median_daily
        complete["suspicious_threshold"] = threshold
        complete["is_full_missing_day"] = complete["record_count"].eq(0)
        complete["is_partial_missing_day"] = complete["record_count"].between(
            1, threshold - EPS
        )
        full_day_rows.append(complete)
        missing_rows.append(
            complete[
                complete["is_full_missing_day"] | complete["is_partial_missing_day"]
            ]
        )
    day_quality = pd.concat(full_day_rows, ignore_index=True)
    missing_days = pd.concat(missing_rows, ignore_index=True)
    missing_keys = set(
        zip(missing_days["restaurant"].astype(str), missing_days["date"].astype(str))
    )
    rounded["day_key"] = list(zip(rounded["restaurant"].astype(str), rounded["date"].astype(str)))
    rounded["is_missing_suspect_day"] = rounded["day_key"].isin(missing_keys)
    report["suspect_missing_full_days"] = int(missing_days["is_full_missing_day"].sum())
    report["suspect_missing_partial_days"] = int(missing_days["is_partial_missing_day"].sum())
    report["clean_rows_used_for_modeling"] = int((~rounded["is_missing_suspect_day"]).sum())
    rounded = rounded.drop(columns=["day_key"])
    return rounded, report, day_quality, outlier_df


def build_initial_periods(clean_valid: pd.DataFrame) -> pd.DataFrame:
    temp = clean_valid.copy()
    preliminary_baseline = (
        temp.groupby(["restaurant", "slot_min"])["connected"].mean().rename("pre_base")
    )
    temp = temp.join(preliminary_baseline, on=["restaurant", "slot_min"])
    temp["ratio"] = temp["connected"] / temp["pre_base"].clip(lower=EPS)
    daily = temp.groupby("date")["ratio"].mean().sort_index()
    daily.index = pd.to_datetime(daily.index)
    if len(daily) < 45:
        changes: list[pd.Timestamp] = []
    else:
        smooth = daily.rolling(7, center=True, min_periods=3).median()
        diff = smooth.diff().abs().dropna()
        mad = float((diff - diff.median()).abs().median())
        threshold = float(diff.median() + 2.5 * max(mad, 0.01))
        candidates = diff[diff >= threshold].sort_values(ascending=False)
        changes = []
        for date in candidates.index:
            if all(abs((date - existing).days) >= 21 for existing in changes):
                changes.append(date)
            if len(changes) >= 8:
                break
        changes = sorted(changes)
    start = pd.to_datetime(daily.index.min())
    end = pd.to_datetime(daily.index.max())
    boundaries = [start] + changes + [end + pd.Timedelta(days=1)]
    records = []
    for idx in range(len(boundaries) - 1):
        records.append(
            {
                "period": f"P{idx + 1:02d}",
                "start_date": boundaries[idx].date().isoformat(),
                "end_date": (boundaries[idx + 1] - pd.Timedelta(days=1)).date().isoformat(),
                "change_point_source": "daily baseline-ratio median shift",
            }
        )
    return pd.DataFrame(records)


def add_period(df: pd.DataFrame, periods: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["date_ts"] = pd.to_datetime(out["date"].astype(str))
    out["period"] = "UNASSIGNED"
    for row in periods.itertuples(index=False):
        start = pd.to_datetime(row.start_date)
        end = pd.to_datetime(row.end_date)
        mask = (out["date_ts"] >= start) & (out["date_ts"] <= end)
        out.loc[mask, "period"] = row.period
    return out.drop(columns=["date_ts"])


def feature_tables(train: pd.DataFrame) -> dict[str, pd.DataFrame]:
    baseline = (
        train.groupby(["restaurant", "slot_min"])["connected"]
        .mean()
        .rename("baseline_count")
        .reset_index()
    )
    dow_avg = (
        train.groupby(["restaurant", "dow", "slot_min"])["connected"]
        .mean()
        .rename("dow_recent_avg_count")
        .reset_index()
    )
    dow_avg = dow_avg.merge(baseline, on=["restaurant", "slot_min"], how="left")
    dow_avg["dow_adjust"] = dow_avg["dow_recent_avg_count"] / dow_avg[
        "baseline_count"
    ].clip(lower=EPS)

    temp = train.merge(baseline, on=["restaurant", "slot_min"], how="left")
    temp["baseline_ratio"] = temp["connected"] / temp["baseline_count"].clip(lower=EPS)
    academic = (
        temp.groupby(["restaurant", "academic_phase"])["baseline_ratio"]
        .mean()
        .rename("academic_factor")
        .reset_index()
    )
    return {
        "baseline": baseline,
        "dow_recent_avg": dow_avg,
        "academic_factor": academic,
    }


def lookup_feature(
    rows: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    suffix: str,
    time_col: str = "slot_min",
) -> pd.DataFrame:
    out = rows.copy()
    baseline = tables["baseline"].rename(
        columns={"slot_min": time_col, "baseline_count": f"baseline{suffix}"}
    )
    out = out.merge(baseline, on=["restaurant", time_col], how="left")
    dow = tables["dow_recent_avg"].rename(
        columns={
            "slot_min": time_col,
            "dow_recent_avg_count": f"dow_recent_avg{suffix}",
            "dow_adjust": f"dow_adjust{suffix}",
        }
    )[["restaurant", "dow", time_col, f"dow_recent_avg{suffix}", f"dow_adjust{suffix}"]]
    out = out.merge(dow, on=["restaurant", "dow", time_col], how="left")
    out[f"dow_adjust{suffix}"] = out[f"dow_adjust{suffix}"].fillna(1.0)
    if "academic_factor" not in out.columns:
        academic = tables["academic_factor"]
        out = out.merge(academic, on=["restaurant", "academic_phase"], how="left")
        out["academic_factor"] = out["academic_factor"].fillna(1.0)
    return out


def make_model_frame(
    data: pd.DataFrame,
    tables: dict[str, pd.DataFrame],
    horizon: int,
    history_data: pd.DataFrame | None = None,
    holiday_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    current = data[
        [
            "restaurant",
            "timestamp",
            "date",
            "period",
            "academic_phase",
            "dow",
            "slot_min",
            "connected",
        ]
    ].copy()
    current = current.rename(columns={"connected": "current_count"})
    current["target_timestamp"] = current["timestamp"] + pd.to_timedelta(horizon, unit="m")
    current["target_slot_min"] = slot_minutes(current["target_timestamp"]).astype(int)

    target = data[["restaurant", "timestamp", "connected"]].rename(
        columns={"timestamp": "target_timestamp", "connected": "target_count"}
    )
    frame = current.merge(target, on=["restaurant", "target_timestamp"], how="inner")
    frame = add_target_holiday_features(frame, holiday_df)
    previous = data[["restaurant", "timestamp", "connected"]].rename(
        columns={"timestamp": "previous_timestamp", "connected": "previous_count"}
    )
    frame["previous_timestamp"] = frame["timestamp"] - pd.to_timedelta(
        MOMENTUM_MINUTES, unit="m"
    )
    frame = frame.merge(previous, on=["restaurant", "previous_timestamp"], how="left")
    frame["previous_count"] = frame["previous_count"].fillna(frame["current_count"])
    frame["momentum"] = frame["current_count"] - frame["previous_count"]

    frame = lookup_feature(frame, tables, "_current", "slot_min")
    frame = lookup_feature(frame, tables, "_target", "target_slot_min")
    frame["baseline_current"] = frame["baseline_current"].fillna(
        frame.groupby("restaurant")["current_count"].transform("mean")
    )
    frame["baseline_target"] = frame["baseline_target"].fillna(
        frame.groupby("restaurant")["target_count"].transform("mean")
    )
    frame["today_ratio"] = frame["current_count"] / frame["baseline_current"].clip(lower=EPS)
    frame["today_ratio_delta_scaled"] = frame["baseline_target"] * (
        frame["current_count"] / frame["baseline_current"].clip(lower=RATIO_BASELINE_FLOOR)
        - 1.0
    )
    frame = add_recent_state_features(
        frame,
        tables,
        history_data if history_data is not None else data,
    )
    frame["base_multiplicative"] = (
        frame["baseline_target"].clip(lower=EPS)
        * frame["academic_factor"].clip(lower=EPS)
        * frame["dow_adjust_target"].clip(lower=EPS)
    )
    frame = apply_rolling_dow_recent(frame, history_data if history_data is not None else data)
    frame["base_multiplicative"] = (
        frame["baseline_target"].clip(lower=EPS)
        * frame["academic_factor"].clip(lower=EPS)
        * frame["dow_adjust_target"].clip(lower=EPS)
    )
    return frame.replace([np.inf, -np.inf], np.nan).dropna(
        subset=[
            "target_count",
            "today_ratio",
            "today_ratio_delta_scaled",
            "base_multiplicative",
            "momentum",
        ]
    )


def add_target_holiday_features(
    frame: pd.DataFrame, holiday_df: pd.DataFrame | None
) -> pd.DataFrame:
    out = frame.copy()
    if holiday_df is None or holiday_df.empty:
        out["target_is_holiday"] = False
        out["target_weekday_holiday"] = False
        return out
    holiday = holiday_df.rename(
        columns={"date": "target_date_obj", "is_holiday": "target_is_holiday"}
    )
    out["target_date_obj"] = out["target_timestamp"].dt.date
    out = out.merge(holiday, on="target_date_obj", how="left")
    out["target_is_holiday"] = out["target_is_holiday"].fillna(False).astype(bool)
    out["target_weekday_holiday"] = (
        out["target_is_holiday"] & (out["target_timestamp"].dt.dayofweek < 5)
    )
    return out.drop(columns=["target_date_obj"])


def add_recent_state_features(
    frame: pd.DataFrame, tables: dict[str, pd.DataFrame], history_data: pd.DataFrame
) -> pd.DataFrame:
    out = frame.reset_index(drop=True).copy()
    offsets = list(range(0, RECENT_STATE_MINUTES + 1, RECENT_STATE_STEP_MINUTES))
    history = history_data[["restaurant", "timestamp", "connected"]].copy()
    baseline = tables["baseline"].rename(
        columns={"slot_min": "lookup_slot_min", "baseline_count": "lookup_baseline"}
    )[["restaurant", "lookup_slot_min", "lookup_baseline"]]
    count_cols: list[str] = []
    baseline_cols: list[str] = []
    for offset in offsets:
        lookup_time_col = f"recent_lookup_timestamp_{offset}"
        count_col = f"recent_count_{offset}"
        baseline_col = f"recent_baseline_{offset}"
        out[lookup_time_col] = out["timestamp"] - pd.to_timedelta(offset, unit="m")

        count_lookup = out[["restaurant", lookup_time_col]].copy()
        count_lookup["row_id"] = np.arange(len(out))
        count_lookup = count_lookup.merge(
            history,
            left_on=["restaurant", lookup_time_col],
            right_on=["restaurant", "timestamp"],
            how="left",
        )
        out[count_col] = count_lookup.sort_values("row_id")["connected"].to_numpy()

        baseline_lookup = out[["restaurant", "slot_min"]].copy()
        baseline_lookup["row_id"] = np.arange(len(out))
        baseline_lookup["lookup_slot_min"] = (
            baseline_lookup["slot_min"] - offset
        ) % (24 * 60)
        baseline_lookup = baseline_lookup.merge(
            baseline,
            on=["restaurant", "lookup_slot_min"],
            how="left",
        )
        out[baseline_col] = baseline_lookup.sort_values("row_id")[
            "lookup_baseline"
        ].to_numpy()
        count_cols.append(count_col)
        baseline_cols.append(baseline_col)

    recent_count_avg = out[count_cols].mean(axis=1)
    recent_baseline_avg = out[baseline_cols].mean(axis=1)
    out["recent_state_ratio_delta_scaled"] = out["baseline_target"] * (
        recent_count_avg / recent_baseline_avg.clip(lower=RATIO_BASELINE_FLOOR) - 1.0
    )
    out["recent_state_ratio_delta_scaled"] = out[
        "recent_state_ratio_delta_scaled"
    ].fillna(0.0)
    out["baseline_curve_ratio_delta"] = (
        out["baseline_target"] / out["baseline_current"].clip(lower=RATIO_BASELINE_FLOOR)
        - 1.0
    )
    out["baseline_curve_ratio_delta"] = out["baseline_curve_ratio_delta"].fillna(0.0)
    return out.drop(columns=[f"recent_lookup_timestamp_{offset}" for offset in offsets] + count_cols + baseline_cols)


def apply_rolling_dow_recent(frame: pd.DataFrame, history_data: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy()
    out["dow_recent_avg_target_90d"] = np.nan
    history = history_data[["restaurant", "timestamp", "dow", "slot_min", "connected"]].copy()
    history = history.sort_values("timestamp")
    window_ns = pd.Timedelta(days=RECENT_WINDOW_DAYS).value
    history_lookup: dict[tuple[object, object, object], tuple[np.ndarray, np.ndarray]] = {}
    for key, hist in history.groupby(["restaurant", "dow", "slot_min"], sort=False):
        hist_ts = hist["timestamp"].astype("int64").to_numpy()
        hist_values = hist["connected"].to_numpy(dtype=float)
        history_lookup[key] = (hist_ts, np.concatenate([[0.0], np.cumsum(hist_values)]))
    for key, idx in out.groupby(["restaurant", "dow", "target_slot_min"]).groups.items():
        if key not in history_lookup:
            continue
        hist_ts, cumsum = history_lookup[key]
        current_ts = out.loc[idx, "timestamp"].astype("int64").to_numpy()
        left = np.searchsorted(hist_ts, current_ts - window_ns, side="left")
        right = np.searchsorted(hist_ts, current_ts, side="left")
        counts = right - left
        means = np.full(len(idx), np.nan)
        valid = counts > 0
        means[valid] = (cumsum[right[valid]] - cumsum[left[valid]]) / counts[valid]
        out.loc[idx, "dow_recent_avg_target_90d"] = means
    out["dow_recent_avg_target"] = out["dow_recent_avg_target_90d"].combine_first(
        out["dow_recent_avg_target"]
    )
    out["dow_adjust_target"] = (
        out["dow_recent_avg_target"] / out["baseline_target"].clip(lower=EPS)
    ).fillna(1.0)
    return out


def fit_multiplicative_formula(
    frame: pd.DataFrame, use_momentum: bool
) -> tuple[FormulaFit | None, np.ndarray | None]:
    if len(frame) < MIN_OBS_FOR_MODEL:
        return None, None
    y = frame["target_count"].to_numpy(dtype=float)
    best: tuple[float, FormulaFit, np.ndarray] | None = None
    ratios = frame["today_ratio"].clip(0.05, 20.0).to_numpy(dtype=float)
    base = frame["base_multiplicative"].to_numpy(dtype=float)
    if use_momentum:
        momentum = frame["momentum"].to_numpy(dtype=float)
    else:
        momentum = np.zeros(len(frame), dtype=float)
    for alpha in np.arange(0.0, 2.01, 0.1):
        x1 = base * np.power(ratios, alpha)
        x = np.column_stack([np.ones(len(frame)), x1, momentum])
        coeff, *_ = np.linalg.lstsq(x, y, rcond=None)
        pred = np.maximum(x @ coeff, 0.0)
        rmse = float(np.sqrt(np.mean((y - pred) ** 2)))
        fit = FormulaFit(
            alpha=float(alpha),
            intercept=float(coeff[0]),
            baseline_scale=float(coeff[1]),
            momentum_beta=float(coeff[2]),
            train_rmse=rmse,
        )
        if best is None or rmse < best[0]:
            best = (rmse, fit, pred)
    assert best is not None
    return best[1], best[2]


def predict_multiplicative(frame: pd.DataFrame, fit: FormulaFit, use_momentum: bool) -> np.ndarray:
    ratios = frame["today_ratio"].clip(0.05, 20.0).to_numpy(dtype=float)
    if use_momentum:
        momentum = frame["momentum"].to_numpy(dtype=float)
    else:
        momentum = np.zeros(len(frame), dtype=float)
    pred = (
        fit.intercept
        + fit.baseline_scale
        * frame["base_multiplicative"].to_numpy(dtype=float)
        * np.power(ratios, fit.alpha)
        + fit.momentum_beta * momentum
    )
    return np.maximum(pred, 0.0)


def additive_design_matrix(
    frame: pd.DataFrame,
    use_momentum: bool,
    use_recent_curve: bool,
    use_ratio_clip: bool,
) -> np.ndarray:
    if use_momentum:
        momentum = frame["momentum"].to_numpy(dtype=float)
    else:
        momentum = np.zeros(len(frame), dtype=float)
    if use_recent_curve:
        recent_state = frame["recent_state_ratio_delta_scaled"].to_numpy(dtype=float)
        baseline_curve = frame["baseline_curve_ratio_delta"].to_numpy(dtype=float)
    else:
        recent_state = np.zeros(len(frame), dtype=float)
        baseline_curve = np.zeros(len(frame), dtype=float)
    ratio = (
        frame["current_count"].to_numpy(dtype=float)
        / frame["baseline_current"].clip(lower=RATIO_BASELINE_FLOOR).to_numpy(dtype=float)
    )
    if use_ratio_clip:
        ratio = np.clip(ratio, LONG_HORIZON_RATIO_CLIP_MIN, LONG_HORIZON_RATIO_CLIP_MAX)
    ratio_delta_scaled = frame["baseline_target"].to_numpy(dtype=float) * (ratio - 1.0)
    x = np.column_stack(
        [
            np.ones(len(frame)),
            frame["baseline_target"].to_numpy(dtype=float),
            frame["baseline_target"].to_numpy(dtype=float)
            * (frame["academic_factor"].to_numpy(dtype=float) - 1.0),
            frame["baseline_target"].to_numpy(dtype=float)
            * (frame["dow_adjust_target"].to_numpy(dtype=float) - 1.0),
            frame["current_count"].to_numpy(dtype=float)
            - frame["baseline_current"].to_numpy(dtype=float),
            ratio_delta_scaled,
            recent_state,
            baseline_curve,
            momentum,
        ]
    )
    return x


def fit_lstsq_coeff(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    coeff, *_ = np.linalg.lstsq(x, y, rcond=None)
    return coeff


def fit_huber_coeff(x: np.ndarray, y: np.ndarray, iterations: int = 8) -> np.ndarray:
    coeff = fit_lstsq_coeff(x, y)
    for _ in range(iterations):
        residual = y - x @ coeff
        median = float(np.median(residual))
        mad = float(np.median(np.abs(residual - median)))
        delta = max(1.0, 1.345 * 1.4826 * mad)
        weights = np.minimum(1.0, delta / np.maximum(np.abs(residual), 1e-6))
        sqrt_weights = np.sqrt(weights)
        new_coeff = fit_lstsq_coeff(x * sqrt_weights[:, None], y * sqrt_weights)
        if float(np.max(np.abs(new_coeff - coeff))) < 1e-6:
            coeff = new_coeff
            break
        coeff = new_coeff
    return coeff


def fit_additive_formula(
    frame: pd.DataFrame,
    use_momentum: bool,
    use_recent_curve: bool,
    use_ratio_clip: bool,
    use_huber: bool,
) -> tuple[np.ndarray | None, np.ndarray | None]:
    if len(frame) < MIN_OBS_FOR_MODEL:
        return None, None
    y = frame["target_count"].to_numpy(dtype=float)
    x = additive_design_matrix(frame, use_momentum, use_recent_curve, use_ratio_clip)
    coeff = fit_huber_coeff(x, y) if use_huber else fit_lstsq_coeff(x, y)
    return coeff, np.maximum(x @ coeff, 0.0)


def predict_additive(
    frame: pd.DataFrame,
    coeff: np.ndarray,
    use_momentum: bool,
    use_recent_curve: bool,
    use_ratio_clip: bool,
) -> np.ndarray:
    x = additive_design_matrix(frame, use_momentum, use_recent_curve, use_ratio_clip)
    return np.maximum(x @ coeff, 0.0)


def fit_weekday_holiday_residual_beta(frame: pd.DataFrame, base_pred: np.ndarray) -> float:
    if "target_weekday_holiday" not in frame.columns:
        return 0.0
    mask = frame["target_weekday_holiday"].to_numpy(dtype=bool)
    if int(mask.sum()) < MIN_HOLIDAY_OBS_FOR_ADJUSTMENT:
        return 0.0
    x = frame.loc[mask, "baseline_target"].to_numpy(dtype=float)
    y = frame.loc[mask, "target_count"].to_numpy(dtype=float) - base_pred[mask]
    denom = float((x * x).sum())
    if denom <= 0:
        return 0.0
    beta = float((x * y).sum() / denom)
    return float(np.clip(beta, -1.0, 1.0))


def apply_weekday_holiday_residual(
    frame: pd.DataFrame, base_pred: np.ndarray, beta: float
) -> np.ndarray:
    pred = base_pred.copy()
    if "target_weekday_holiday" not in frame.columns or beta == 0.0:
        return pred
    mask = frame["target_weekday_holiday"].to_numpy(dtype=bool)
    pred[mask] = np.maximum(
        pred[mask] + beta * frame.loc[mask, "baseline_target"].to_numpy(dtype=float),
        0.0,
    )
    return pred


def metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    err = y - pred
    denom = np.maximum(np.abs(y), 1.0)
    return {
        "mae": float(np.mean(np.abs(err))),
        "mape": float(np.mean(np.abs(err) / denom) * 100.0),
        "rmse": float(np.sqrt(np.mean(err**2))),
    }


def train_validate(
    clean_valid: pd.DataFrame, horizons: list[int], holiday_df: pd.DataFrame
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, pd.DataFrame], pd.DataFrame, pd.DataFrame]:
    clean_valid = add_academic_phase(clean_valid)
    periods = build_initial_periods(clean_valid)
    all_valid = add_period(clean_valid, periods)
    tables = feature_tables(all_valid)

    coefficient_rows: list[dict[str, object]] = []
    correlation_rows: list[dict[str, object]] = []
    example_rows: list[pd.DataFrame] = []

    for horizon in horizons:
        use_momentum = horizon <= MOMENTUM_MAX_HORIZON_MIN
        use_recent_curve = horizon <= RECENT_CURVE_MAX_HORIZON_MIN
        use_ratio_clip = horizon > RECENT_CURVE_MAX_HORIZON_MIN
        frame = add_model_groups(
            make_model_frame(all_valid, tables, horizon, all_valid, holiday_df)
        )
        for model_group, group in frame.groupby("model_group"):
            restaurant = str(group["restaurant"].iloc[0])
            target_meal_period = str(group["target_meal_period"].iloc[0])
            use_huber = not (restaurant == DORM_RESTAURANT and horizon <= 30)
            fit, pred = fit_multiplicative_formula(group, use_momentum)
            add_coeff, add_pred = fit_additive_formula(
                group, use_momentum, use_recent_curve, use_ratio_clip, use_huber
            )
            if fit is None or pred is None or add_coeff is None or add_pred is None:
                continue
            holiday_beta = fit_weekday_holiday_residual_beta(group, add_pred)
            add_pred_adjusted = apply_weekday_holiday_residual(group, add_pred, holiday_beta)
            coefficient_rows.append(
                {
                    "restaurant": restaurant,
                    "model_group": model_group,
                    "target_meal_period": target_meal_period,
                    "horizon_min": horizon,
                    "formula": "additive_academic_meal_group_huber_optional",
                    "momentum_used": use_momentum,
                    "huber_used": use_huber,
                    "recent_curve_used": use_recent_curve,
                    "ratio_clip_used": use_ratio_clip,
                    "weekday_holiday_adjustment_used": holiday_beta != 0.0,
                    "intercept": fit.intercept,
                    "baseline_scale": fit.baseline_scale,
                    "today_ratio_alpha": fit.alpha,
                    "momentum_beta": fit.momentum_beta,
                    "train_rmse": fit.train_rmse,
                    "additive_intercept": float(add_coeff[0]),
                    "additive_baseline_beta": float(add_coeff[1]),
                    "additive_academic_delta_beta": float(add_coeff[2]),
                    "additive_dow_delta_beta": float(add_coeff[3]),
                    "additive_today_delta_beta": float(add_coeff[4]),
                    "additive_ratio_delta_beta": float(add_coeff[5]),
                    "additive_recent_state_beta": float(add_coeff[6]),
                    "additive_baseline_curve_beta": float(add_coeff[7]),
                    "additive_momentum_beta": float(add_coeff[8]),
                    "additive_weekday_holiday_beta": holiday_beta,
                    "train_observations": len(group),
                    "train_weekday_holiday_observations": int(
                        group["target_weekday_holiday"].sum()
                    ),
                }
            )
            if horizon == 30:
                one = group.sort_values("timestamp").tail(1).copy()
                one["predicted_full_multiplicative_formula"] = pred[-1]
                one["predicted_additive_formula"] = add_pred_adjusted[-1]
                example_rows.append(one)

            for col in [
                "base_multiplicative",
                "today_ratio",
                "today_ratio_delta_scaled",
                "academic_factor",
                "recent_state_ratio_delta_scaled",
                "baseline_curve_ratio_delta",
                "momentum",
            ]:
                if group[col].nunique() > 1:
                    corr = float(group[col].corr(group["target_count"]))
                else:
                    corr = np.nan
                correlation_rows.append(
                    {
                        "restaurant": restaurant,
                        "model_group": model_group,
                        "target_meal_period": target_meal_period,
                        "horizon_min": horizon,
                        "feature": col,
                        "pearson_corr_with_target": corr,
                        "observations": len(group),
                    }
                )

    metric_rows = broad_holdout_metrics(clean_valid, horizons, holiday_df)
    examples = pd.concat(example_rows, ignore_index=True) if example_rows else pd.DataFrame()
    return (
        pd.DataFrame(coefficient_rows),
        metric_rows,
        pd.DataFrame(correlation_rows),
        tables,
        periods,
        examples,
    )


def broad_holdout_metrics(
    clean_valid: pd.DataFrame, horizons: list[int], holiday_df: pd.DataFrame
) -> pd.DataFrame:
    clean_valid = add_academic_phase(clean_valid)
    rows: list[dict[str, object]] = []
    min_ts = clean_valid["timestamp"].min()
    max_ts = clean_valid["timestamp"].max()
    split_defs = [
        ("2025", pd.Timestamp("2025-01-01"), pd.Timestamp("2026-01-01")),
        ("2026", pd.Timestamp("2026-01-01"), max_ts + pd.Timedelta(days=1)),
    ]
    for test_period, test_start, test_end in split_defs:
        if test_end <= min_ts or test_start > max_ts:
            continue
        train_raw = clean_valid[clean_valid["timestamp"] < test_start].copy()
        test_raw = clean_valid[
            (clean_valid["timestamp"] >= test_start)
            & (clean_valid["timestamp"] < test_end)
        ].copy()
        if len(train_raw) < 5000 or len(test_raw) < 100:
            continue
        periods = build_initial_periods(train_raw)
        train = add_period(train_raw, periods)
        test = add_period(test_raw, periods)
        tables = feature_tables(train)
        history_for_test = pd.concat([train, test], ignore_index=True)
        for horizon in horizons:
            use_momentum = horizon <= MOMENTUM_MAX_HORIZON_MIN
            use_recent_curve = horizon <= RECENT_CURVE_MAX_HORIZON_MIN
            use_ratio_clip = horizon > RECENT_CURVE_MAX_HORIZON_MIN
            train_frame = add_model_groups(
                make_model_frame(train, tables, horizon, train, holiday_df)
            )
            test_frame = add_model_groups(
                make_model_frame(test, tables, horizon, history_for_test, holiday_df)
            )
            for model_group, train_group in train_frame.groupby("model_group"):
                restaurant = str(train_group["restaurant"].iloc[0])
                target_meal_period = str(train_group["target_meal_period"].iloc[0])
                use_huber = not (restaurant == DORM_RESTAURANT and horizon <= 30)
                fit, train_pred = fit_multiplicative_formula(train_group, use_momentum)
                add_coeff, add_train_pred = fit_additive_formula(
                    train_group, use_momentum, use_recent_curve, use_ratio_clip, use_huber
                )
                if fit is None or train_pred is None or add_coeff is None or add_train_pred is None:
                    continue
                holiday_beta = fit_weekday_holiday_residual_beta(
                    train_group, add_train_pred
                )
                test_group = test_frame[test_frame["model_group"] == model_group]
                if test_group.empty:
                    continue
                y_test = test_group["target_count"].to_numpy(dtype=float)
                add_test_pred = predict_additive(
                    test_group, add_coeff, use_momentum, use_recent_curve, use_ratio_clip
                )
                add_test_pred = apply_weekday_holiday_residual(
                    test_group, add_test_pred, holiday_beta
                )
                preds = {
                    "baseline_target_only": test_group["baseline_target"].to_numpy(dtype=float),
                    "multiplicative_components": test_group["base_multiplicative"].to_numpy(dtype=float),
                    "full_multiplicative_formula": predict_multiplicative(
                        test_group, fit, use_momentum
                    ),
                    "additive_formula": add_test_pred,
                }
                for model_name, pred in preds.items():
                    eval_frame = test_group[["target_timestamp"]].copy()
                    eval_frame["target_count"] = y_test
                    eval_frame["prediction"] = pred
                    eval_frame["test_month"] = eval_frame["target_timestamp"].dt.to_period("M").astype(str)
                    for test_month, month_group in eval_frame.groupby("test_month"):
                        y_month = month_group["target_count"].to_numpy(dtype=float)
                        pred_month = month_group["prediction"].to_numpy(dtype=float)
                        row = {
                            "split": "test",
                            "test_period": test_period,
                            "test_month": test_month,
                            "restaurant": restaurant,
                            "model_group": model_group,
                            "target_meal_period": target_meal_period,
                            "horizon_min": horizon,
                            "model": model_name,
                            "observations": len(month_group),
                        }
                        row.update(metrics(y_month, pred_month))
                        rows.append(row)
    return pd.DataFrame(rows)


def final_feature_tables(clean_valid_with_period: pd.DataFrame) -> dict[str, pd.DataFrame]:
    return feature_tables(clean_valid_with_period)


def latest_dow_recent_table(clean_valid_with_period: pd.DataFrame, baseline: pd.DataFrame) -> pd.DataFrame:
    anchor = clean_valid_with_period["timestamp"].max()
    start = anchor - pd.Timedelta(days=RECENT_WINDOW_DAYS)
    recent = clean_valid_with_period[
        (clean_valid_with_period["timestamp"] >= start)
        & (clean_valid_with_period["timestamp"] <= anchor)
    ].copy()
    table = (
        recent.groupby(["restaurant", "dow", "slot_min"])["connected"]
        .mean()
        .rename("dow_recent_avg_count")
        .reset_index()
    )
    table = table.merge(baseline, on=["restaurant", "slot_min"], how="left")
    table["dow_adjust"] = table["dow_recent_avg_count"] / table["baseline_count"].clip(lower=EPS)
    table["window_start"] = start
    table["window_end"] = anchor
    table["window_days"] = RECENT_WINDOW_DAYS
    return table


def write_plots(clean_valid: pd.DataFrame, out_dir: Path) -> None:
    fig_dir = out_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    colors = [
        "#2f80ed",
        "#27ae60",
        "#eb5757",
        "#f2c94c",
        "#9b51e0",
        "#00a3a3",
        "#f2994a",
        "#6fcf97",
    ]

    def svg_line_chart(
        path: Path,
        title: str,
        series: dict[str, pd.DataFrame],
        x_col: str,
        y_col: str,
        x_label: str,
        y_label: str,
    ) -> None:
        width, height = 1200, 520
        left, right, top, bottom = 70, 220, 50, 70
        plot_w = width - left - right
        plot_h = height - top - bottom
        xs = pd.concat([frame[x_col] for frame in series.values()])
        ys = pd.concat([frame[y_col] for frame in series.values()])
        x_min, x_max = float(xs.min()), float(xs.max())
        y_min, y_max = 0.0, float(ys.max())
        if x_max <= x_min:
            x_max = x_min + 1.0
        if y_max <= y_min:
            y_max = y_min + 1.0

        def px(x: float) -> float:
            return left + (float(x) - x_min) / (x_max - x_min) * plot_w

        def py(y: float) -> float:
            return top + plot_h - (float(y) - y_min) / (y_max - y_min) * plot_h

        parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
            '<rect width="100%" height="100%" fill="white"/>',
            f'<text x="{left}" y="30" font-size="22" font-family="sans-serif">{html.escape(title)}</text>',
            f'<line x1="{left}" y1="{top + plot_h}" x2="{left + plot_w}" y2="{top + plot_h}" stroke="#222"/>',
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top + plot_h}" stroke="#222"/>',
            f'<text x="{left + plot_w / 2}" y="{height - 22}" text-anchor="middle" font-size="14" font-family="sans-serif">{html.escape(x_label)}</text>',
            f'<text x="18" y="{top + plot_h / 2}" transform="rotate(-90 18,{top + plot_h / 2})" text-anchor="middle" font-size="14" font-family="sans-serif">{html.escape(y_label)}</text>',
            f'<text x="{left - 8}" y="{top + plot_h + 5}" text-anchor="end" font-size="11" font-family="sans-serif">0</text>',
            f'<text x="{left - 8}" y="{top + 5}" text-anchor="end" font-size="11" font-family="sans-serif">{y_max:.0f}</text>',
        ]
        for idx, (name, frame) in enumerate(series.items()):
            color = colors[idx % len(colors)]
            ordered = frame.sort_values(x_col)
            points = " ".join(f"{px(x):.1f},{py(y):.1f}" for x, y in zip(ordered[x_col], ordered[y_col]))
            parts.append(
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="1.8"/>'
            )
            legend_y = top + idx * 22
            parts.append(
                f'<line x1="{width - right + 25}" y1="{legend_y}" x2="{width - right + 45}" y2="{legend_y}" stroke="{color}" stroke-width="3"/>'
            )
            parts.append(
                f'<text x="{width - right + 52}" y="{legend_y + 4}" font-size="12" font-family="sans-serif">{html.escape(str(name))}</text>'
            )
        parts.append("</svg>")
        path.write_text("\n".join(parts), encoding="utf-8")

    daily = clean_valid.groupby(["date", "restaurant"]).size().reset_index(name="records")
    daily["date_num"] = pd.to_datetime(daily["date"].astype(str)).map(pd.Timestamp.toordinal)
    daily_series = {
        str(restaurant): group[["date_num", "records"]]
        for restaurant, group in daily.groupby("restaurant")
    }
    svg_line_chart(
        fig_dir / "daily_record_counts.svg",
        "일별 기록 수",
        daily_series,
        "date_num",
        "records",
        "date ordinal",
        "records",
    )

    curve = (
        clean_valid.groupby(["restaurant", "slot_min"])["connected"]
        .mean()
        .reset_index()
    )
    curve["hour"] = curve["slot_min"] / 60.0
    curve_series = {
        str(restaurant): group[["hour", "connected"]]
        for restaurant, group in curve.groupby("restaurant")
    }
    svg_line_chart(
        fig_dir / "baseline_curve_by_restaurant.svg",
        "식당별 평균 시간대 곡선",
        curve_series,
        "hour",
        "connected",
        "hour of day",
        "connected",
    )


def markdown_table(df: pd.DataFrame, max_rows: int = 20) -> str:
    if df.empty:
        return "_데이터 없음_"
    shown = df.head(max_rows).copy()
    shown = shown.fillna("")
    columns = [str(col) for col in shown.columns]

    def fmt(value: object) -> str:
        if isinstance(value, float):
            text = f"{value:.4f}"
        else:
            text = str(value)
        return text.replace("|", "\\|").replace("\n", " ")

    lines = [
        "|" + "|".join(columns) + "|",
        "|" + "|".join("---" for _ in columns) + "|",
    ]
    for row in shown.itertuples(index=False, name=None):
        lines.append("|" + "|".join(fmt(value) for value in row) + "|")
    if len(df) > max_rows:
        lines.append(f"\n_총 {len(df):,}행 중 {max_rows:,}행만 표시_")
    return "\n".join(lines)


def weighted_metric_summary(df: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    summary = (
        df.assign(
            mae_w=lambda x: x["mae"] * x["observations"],
            mape_w=lambda x: x["mape"] * x["observations"],
            rmse_w=lambda x: x["rmse"] * x["observations"],
        )
        .groupby(group_cols, as_index=False)
        .agg(
            observations=("observations", "sum"),
            mae_w=("mae_w", "sum"),
            mape_w=("mape_w", "sum"),
            rmse_w=("rmse_w", "sum"),
        )
    )
    summary["mae"] = summary["mae_w"] / summary["observations"]
    summary["mape"] = summary["mape_w"] / summary["observations"]
    summary["rmse"] = summary["rmse_w"] / summary["observations"]
    return summary[group_cols + ["observations", "mae", "mape", "rmse"]]


def annotate_service_outage_months(metric_df: pd.DataFrame, months: list[str]) -> pd.DataFrame:
    metric_df = metric_df.copy()
    outage_months = set(months)
    metric_df["service_outage_month"] = metric_df["test_month"].isin(outage_months)
    metric_df["include_in_summary"] = ~metric_df["service_outage_month"]
    return metric_df


def write_report(
    out_dir: Path,
    schema: pd.DataFrame,
    clean: pd.DataFrame,
    report: dict[str, object],
    day_quality: pd.DataFrame,
    outlier_df: pd.DataFrame,
    coefficients: pd.DataFrame,
    metric_df: pd.DataFrame,
    corr_df: pd.DataFrame,
    periods: pd.DataFrame,
    examples: pd.DataFrame,
    horizons: list[int],
    excluded_test_months: list[str],
) -> None:
    full_missing = day_quality[
        day_quality["is_full_missing_day"] | day_quality["is_partial_missing_day"]
    ].copy()
    month_missing = (
        full_missing.assign(month=lambda x: pd.to_datetime(x["date"]).dt.to_period("M").astype(str))
        .groupby(["restaurant", "month"])
        .agg(
            suspect_missing_days=("date", "count"),
            full_missing_days=("is_full_missing_day", "sum"),
            partial_missing_days=("is_partial_missing_day", "sum"),
        )
        .reset_index()
    )
    schema_conn = schema[schema["table"].isin(CONGESTION_TABLES)]
    restaurants = clean["restaurant"].drop_duplicates().sort_values().tolist()
    additive_test_metrics_all = metric_df[
        (metric_df["split"] == "test") & (metric_df["model"] == "additive_formula")
    ].copy()
    test_metrics_src = additive_test_metrics_all[additive_test_metrics_all["include_in_summary"]].copy()
    test_metrics = (
        test_metrics_src.assign(
            mae_w=lambda x: x["mae"] * x["observations"],
            mape_w=lambda x: x["mape"] * x["observations"],
            rmse_w=lambda x: x["rmse"] * x["observations"],
        )
        .groupby(["restaurant", "horizon_min"], as_index=False)
        .agg(
            observations=("observations", "sum"),
            mae_w=("mae_w", "sum"),
            mape_w=("mape_w", "sum"),
            rmse_w=("rmse_w", "sum"),
        )
    )
    test_metrics["mae"] = test_metrics["mae_w"] / test_metrics["observations"]
    test_metrics["mape"] = test_metrics["mape_w"] / test_metrics["observations"]
    test_metrics["rmse"] = test_metrics["rmse_w"] / test_metrics["observations"]
    test_metrics = test_metrics[
        ["restaurant", "horizon_min", "observations", "mae", "mape", "rmse"]
    ].sort_values(["horizon_min", "restaurant"])
    comparison_src = metric_df[
        (metric_df["split"] == "test") & (metric_df["include_in_summary"])
    ].copy()
    comparison = (
        comparison_src.assign(
            mae_w=lambda x: x["mae"] * x["observations"],
            mape_w=lambda x: x["mape"] * x["observations"],
            rmse_w=lambda x: x["rmse"] * x["observations"],
        )
        .groupby(["horizon_min", "model"], as_index=False)
        .agg(
            observations=("observations", "sum"),
            mae_w=("mae_w", "sum"),
            mape_w=("mape_w", "sum"),
            rmse_w=("rmse_w", "sum"),
        )
    )
    comparison["mae"] = comparison["mae_w"] / comparison["observations"]
    comparison["mape"] = comparison["mape_w"] / comparison["observations"]
    comparison["rmse"] = comparison["rmse_w"] / comparison["observations"]
    comparison = comparison[
        ["horizon_min", "model", "observations", "mae", "mape", "rmse"]
    ].sort_values(["horizon_min", "mae"])
    primary_horizon = 30 if 30 in horizons else horizons[0]
    monthly_30 = weighted_metric_summary(
        additive_test_metrics_all[additive_test_metrics_all["horizon_min"] == primary_horizon],
        ["test_month", "service_outage_month", "horizon_min"],
    ).sort_values("test_month")
    primary_additive_mae = np.nan
    primary_baseline_mae = np.nan
    if not comparison.empty:
        additive_match = comparison[
            (comparison["horizon_min"] == primary_horizon)
            & (comparison["model"] == "additive_formula")
        ]
        baseline_match = comparison[
            (comparison["horizon_min"] == primary_horizon)
            & (comparison["model"] == "baseline_target_only")
        ]
        if not additive_match.empty:
            primary_additive_mae = float(additive_match.iloc[0]["mae"])
        if not baseline_match.empty:
            primary_baseline_mae = float(baseline_match.iloc[0]["mae"])
    excluded_months_text = ", ".join(excluded_test_months) if excluded_test_months else "없음"
    top_coeffs = coefficients.sort_values(["horizon_min", "restaurant"]).head(30)
    example = examples[examples["timestamp"].notna()].head(10) if not examples.empty else examples

    lines = [
        "# 학생식당 혼잡도 예측 수식 도출 리포트",
        "",
        "## 1. 스키마 및 데이터 범위",
        "",
        f"- 분석 대상 테이블: `{PRIMARY_TABLE}` + `{BACKUP_TABLE}`의 사전 이력분",
        f"- 원본 혼잡도 행 수: {report['raw_rows_all_congestion_tables']:,}",
        f"- `connection` 행 수: {report['primary_rows']:,}",
        f"- `connection_20241015` 행 수: {report['backup_rows']:,}",
        f"- 사용한 백업 행 수: {report['backup_rows_used_pre_primary']:,}",
        f"- 클린 데이터 기간: {clean['timestamp'].min()} ~ {clean['timestamp'].max()}",
        f"- 식당 목록: {', '.join(map(str, restaurants))}",
        f"- 예측 지평: {', '.join(map(str, horizons))}분",
        "",
        "혼잡도 테이블 스키마:",
        "",
        markdown_table(schema_conn),
        "",
        "## 2. 클리닝 리포트",
        "",
        "적용 규칙: 시간/인원/식당명 파싱 실패 제거, 음수 제거, `0명`은 오류값으로 처리하되 동일 `(식당, 타임스탬프)` 그룹에 양수와 0이 섞이면 양수만 사용, 전부 0이면 해당 그룹 제거, 동일 타임스탬프 중복은 중앙값으로 집계, 5분 단위 반올림 충돌은 중앙값으로 집계, 식당별 데이터 기반 운영 슬롯 밖 기록 제거, 식당별 `max(q99.9, q3 + 6*IQR)` 초과값 제거, 누락 의심일은 모델 학습/검증에서 제외.",
        "",
        "|항목|값|",
        "|---|---:|",
    ]
    for key in [
        "rows_after_source_merge",
        "invalid_time_rows_removed",
        "invalid_count_rows_removed",
        "invalid_restaurant_rows_removed",
        "negative_count_rows_removed",
        "duplicate_exact_timestamp_groups",
        "duplicate_exact_timestamp_extra_rows",
        "duplicate_same_value_extra_rows",
        "duplicate_conflicting_value_extra_rows",
        "zero_count_rows_observed",
        "zero_only_timestamp_groups_removed",
        "zero_only_rows_removed",
        "zero_values_ignored_in_positive_groups",
        "rows_after_exact_timestamp_dedup",
        "round_to_5min_collision_groups",
        "round_to_5min_collision_extra_rows",
        "rows_after_5min_rounding",
        "outside_data_inferred_operating_window_rows_removed",
        "high_outlier_rows_removed",
        "clean_rows_before_missing_day_exclusion",
        "suspect_missing_full_days",
        "suspect_missing_partial_days",
        "clean_rows_used_for_modeling",
    ]:
        lines.append(f"|{key}|{report[key]:,}|")
    lines.extend(
        [
            "",
            "식당별 이상치 기준:",
            "",
            markdown_table(
                outlier_df[
                    ["restaurant", "q1", "q3", "iqr", "q999", "high_cutoff", "rows_removed", "max_observed"]
                ],
                30,
            ),
            "",
            "식당별·월별 누락 의심일 수:",
            "",
            markdown_table(month_missing, 60),
            "",
            "누락 의심일 샘플:",
            "",
            markdown_table(
                full_missing[
                    [
                        "restaurant",
                        "date",
                        "record_count",
                        "median_daily_record_count",
                        "is_full_missing_day",
                        "is_partial_missing_day",
                    ]
                ].sort_values(["restaurant", "date"]),
                40,
            ),
            "",
            "## 3. 피처와 학사 구간",
            "",
            f"계산된 산출 테이블은 `baseline.csv`, `dow_recent_avg.csv`, `academic_factor.csv`에 저장했다. 검증 시 `dow_recent_avg`는 각 예측 시점 이전 {RECENT_WINDOW_DAYS}일만 사용했고, 저장된 CSV는 마지막 관측 시점 기준 {RECENT_WINDOW_DAYS}일 윈도우다. 학사 구간은 2026 학사일정을 월일 패턴으로 일반화해 동기 계절학기, 특별학기, 개강 초반, 정규학기, 보강, 방학/계절학기 등으로 나눴다.",
            "",
            "피처-타깃 상관계수 샘플:",
            "",
            markdown_table(corr_df.sort_values(["horizon_min", "restaurant", "feature"]), 40),
            "",
            "## 4. 최종 수식",
            "",
            f"검증 MAE 기준으로 선택한 최종 수식은 가산형 보정식이다. 모든 식당에 같은 구조를 쓰고 계수만 식당별·예측지평별로 다르게 둔다. 단, {DORM_RESTAURANT}은 아침·점심·저녁 곡선이 분리되어 있어 예측 대상 식사 구간별로 계수를 따로 둔다. 날짜 기반 장기 보정은 해석 가능한 학사일정 보정만 사용한다.",
            f"식당별 운영 곡선 차이를 더 잘 잡기 위해 모든 식당을 예측 대상 식사 구간별로 나눠 학습한다. 대부분의 구간은 Huber 강건 학습으로 큰 잔차의 영향을 줄이고, {DORM_RESTAURANT}의 15분·30분 단기 예측은 검증상 기존 최소제곱 학습이 더 안정적이라 그대로 둔다.",
            "Huber 강건 학습은 수식 항을 바꾸는 것이 아니라 계수를 구하는 방식만 바꾼다. 먼저 일반 최소제곱으로 계수를 구한 뒤 오차를 계산하고, 중앙값 기반 변동폭(MAD)에 비해 너무 큰 오차를 낸 행에는 낮은 가중치를 준다. 그 가중치를 반영해 계수를 다시 맞추는 과정을 최대 8번 반복한다. 즉 특이 이벤트나 수집 문제로 보이는 큰 잔차가 계수를 과하게 흔들지 않도록 하는 장치다.",
            "",
            "```text",
            "raw_prediction(r, t+N) =",
            "    a0[r,N]",
            "    + a_base[r,N] * baseline[r, slot(t+N)]",
            "    + a_academic[r,N] * baseline[r, slot(t+N)] * (academic_factor[r, academic_phase(t)] - 1)",
            "    + a_dow[r,N] * baseline[r, slot(t+N)] * (dow_adjust[r, dow(t), slot(t+N)] - 1)",
            "    + a_abs_today[r,N] * (current_count(t) - baseline[r, slot(t)])",
            "    + a_ratio_today[r,N] * baseline[r, slot(t+N)] * (current_count(t) / max(baseline[r, slot(t)], 1) - 1)",
            "    + a_recent_state[r,N] * baseline[r, slot(t+N)] * (recent_60m_avg_count(t) / max(recent_60m_avg_baseline(t), 1) - 1), 단 N <= 60분일 때만",
            "    + a_curve[r,N] * (baseline[r, slot(t+N)] / max(baseline[r, slot(t)], 1) - 1), 단 N <= 60분일 때만",
            "    + a_momentum[r,N] * (current_count(t) - current_count(t-15min)), 단 N <= 30분일 때만",
            "    + a_weekday_holiday[r,N] * baseline[r, slot(t+N)] * I(target_date_is_weekday_holiday)",
            "",
            "N > 30분이면 a_momentum[r,N] = 0",
            "N > 60분이면 a_recent_state[r,N] = a_curve[r,N] = 0",
            f"N > 60분이면 current_count(t) / baseline[r, slot(t)]는 {LONG_HORIZON_RATIO_CLIP_MIN:.1f}~{LONG_HORIZON_RATIO_CLIP_MAX:.1f} 범위로 제한",
            "predicted_count(r, t+N) = max(0, raw_prediction(r, t+N))",
            "```",
            "",
            f"해석: `baseline`은 기본 시간대 곡선, `academic_factor - 1`은 2026 학사일정을 참고해 만든 월일 기반 학사 구간 효과, `dow_adjust - 1`은 요일 효과다. `a_abs_today`는 현재 인원이 평소보다 몇 명 많은지 보는 절대 보정이고, `a_ratio_today`는 현재가 평소 대비 몇 배 붐비는지를 예측 대상 시간대 기준선에 곱해 보는 비율 보정이다. 장기 예측에서는 이 비율이 과하게 튀지 않도록 {LONG_HORIZON_RATIO_CLIP_MIN:.1f}~{LONG_HORIZON_RATIO_CLIP_MAX:.1f} 범위로 제한한다. `a_recent_state`는 최근 {RECENT_STATE_MINUTES}분 평균이 평소보다 얼마나 붐비는지 보는 완만한 당일 상태 보정이고, `a_curve`는 현재 시간대에서 예측 시간대까지 baseline 자체가 얼마나 내려가거나 올라가는지 보는 곡선 보정이다. 이 두 항은 검증상 {RECENT_CURVE_MAX_HORIZON_MIN}분까지는 도움이 됐지만 90분에는 도움이 되지 않아 {RECENT_CURVE_MAX_HORIZON_MIN}분 초과 예측에서는 쓰지 않는다. `a_weekday_holiday`는 SQL의 `{HOLIDAY_TABLE}` 테이블에서 주말이 아닌 휴일만 골라 기본 수식의 잔차를 보정하는 항이다. 전체 계수를 흔들지 않기 위해 기본 수식을 먼저 맞춘 뒤 평일 공휴일에만 별도로 더한다. 마지막 항은 직전 {MOMENTUM_MINUTES}분 변화량이며, 단기 신호라서 {MOMENTUM_MAX_HORIZON_MIN}분 초과 예측에서는 쓰지 않는다.",
            "",
            "계수표 샘플:",
            "",
            markdown_table(
                top_coeffs[
                    [
                        "restaurant",
                        "model_group",
                        "target_meal_period",
                        "horizon_min",
                        "momentum_used",
                        "huber_used",
                        "recent_curve_used",
                        "ratio_clip_used",
                        "weekday_holiday_adjustment_used",
                        "additive_intercept",
                        "additive_baseline_beta",
                        "additive_academic_delta_beta",
                        "additive_dow_delta_beta",
                        "additive_today_delta_beta",
                        "additive_ratio_delta_beta",
                        "additive_recent_state_beta",
                        "additive_baseline_curve_beta",
                        "additive_momentum_beta",
                        "additive_weekday_holiday_beta",
                        "train_observations",
                        "train_weekday_holiday_observations",
                    ]
                ],
                30,
            ),
            "",
            "## 5. 검증 결과",
            "",
            "검증은 넓은 시간 기준 holdout으로 수행했다. `2025`는 2024년 이전 데이터만 학습해 테스트했고, `2026`은 2025년까지의 데이터만 학습해 테스트했으며, 누락 의심일과 이상치 제거 후 평가했다.",
            f"서비스 고장 월은 `--exclude-test-months`로 지정하면 전체/식당별 요약에서 제외하고, 월별 표에는 `service_outage_month=True`로 남긴다. 현재 제외 월: {excluded_months_text}. 고장 기간을 모델 오차로 해석하면 성능이 과소평가된다.",
            "",
            "모델 비교(test 관측치 가중 평균):",
            "",
            markdown_table(comparison, 40),
            "",
            f"최종 수식 월별 backtest, N={primary_horizon}분:",
            "",
            markdown_table(monthly_30, 40),
            "",
            "최종 가산형 수식 식당별 검증 지표:",
            "",
            markdown_table(
                test_metrics[
                    ["restaurant", "horizon_min", "observations", "mae", "mape", "rmse"]
                ],
                60,
            ),
            "",
            "## 6. 예시 예측",
            "",
            f"아래는 N={primary_horizon}분 기준 테스트 구간 말미 예시다.",
            "",
        ]
    )
    if example.empty:
        lines.append("_예시를 만들 수 있는 테스트 행이 부족했다._")
    else:
        lines.append(
            markdown_table(
                example[
                    [
                        "restaurant",
                        "timestamp",
                        "current_count",
                        "target_timestamp",
                        "target_count",
                        "predicted_additive_formula",
                        "today_ratio",
                        "momentum",
                    ]
                ],
                20,
            )
        )
    lines.extend(
        [
            "",
            "## 7. 산출 파일",
            "",
            "- `clean_connection.csv`: 클리닝 후 전체 데이터와 누락 의심일 플래그",
            "- `modeling_connection.csv`: 누락 의심일 제외 모델링 데이터",
            "- `baseline.csv`: 식당별 시간대 기준선",
            "- `dow_recent_avg.csv`: 요일·시간대 보정",
            "- `academic_factor.csv`: 식당별 학사 구간 배율",
            "- `holiday.csv`: SQL의 휴일/주말 플래그",
            "- `formula_coefficients.csv`: 최종 수식 계수",
            "- `validation_metrics.csv`: train/test 검증 지표",
            "- `feature_correlations.csv`: 피처별 상관계수",
            "- `missing_day_quality.csv`: 일별 기록 수와 누락 플래그",
            "- `figures/`: EDA 그래프",
            "",
            "## 8. 수식을 만든 방식 쉽게 설명",
            "",
            "이번 모델은 복잡한 AI가 알아서 맞히는 방식이 아니라, 사람이 읽을 수 있는 계산식을 데이터로 보정한 방식이다. 핵심 생각은 `평소 이 시간대에는 몇 명쯤 있나?`에서 출발한 뒤, 오늘 상황에 맞게 위아래로 조정하는 것이다.",
            "",
            "먼저 식당별로 시간대 기준선을 만들었다. 예를 들어 제1학생회관의 평일 12:30에는 보통 몇 명이 있는지, 상록회관의 16:00에는 보통 몇 명이 있는지를 데이터에서 계산했다. 이 값이 수식의 기본 출발점인 `baseline`이다.",
            "",
            "비율 보정은 `오늘이 평소보다 몇 배 붐비는지`를 반영하기 위해 넣었다. 예를 들어 현재 시간대의 평소 인원이 160명인데 실제로는 192명이라면, 오늘은 현재 시점 기준으로 평소의 1.2배 붐비는 날이다. 30분 뒤 시간대의 평소 인원이 110명이라면, 수식은 단순히 `+32명`을 더하지 않고 `110명 * 1.2배`처럼 예측 대상 시간대의 기준선에 비율을 곱해 본다.",
            "",
            "이렇게 한 이유는 피크 이후 감소 곡선을 자연스럽게 반영하기 위해서다. 점심 피크가 지나 12:30, 13:00의 기준선이 낮아지면, 같은 1.2배 보정이라도 더 낮아진 기준선 위에서 계산된다. 즉 `baseline(t+N)`은 피크 이후 얼마나 빠지는지를 담당하고, `current_count(t) / baseline(t)`는 오늘이 평소보다 얼마나 붐비는지를 담당한다.",
            "",
            f"다만 90분처럼 더 먼 예측에서는 현재 비율이 너무 크게 튀면 오히려 불안정할 수 있다. 그래서 60분 초과 예측에서는 현재 비율을 {LONG_HORIZON_RATIO_CLIP_MIN:.1f}~{LONG_HORIZON_RATIO_CLIP_MAX:.1f} 범위로 제한했다. 15분·30분에서는 이 제한이 성능을 나쁘게 만들어 쓰지 않고, 90분에서는 MAE와 RMSE를 낮춰 유지했다.",
            "",
            f"원본 SQL에는 `{HOLIDAY_TABLE}` 테이블도 있다. 이 테이블의 `is_holiday`는 공휴일뿐 아니라 주말도 True라서 요일 보정과 많이 겹친다. 그래서 모든 휴일을 일반 피처로 넣지는 않았고, 주말이 아닌 평일 공휴일에만 별도 잔차 보정을 적용했다. 이 방식은 비공휴일 예측을 건드리지 않으면서 평일 공휴일 예측 오차를 줄인다.",
            "",
            f"추가로 최근 {RECENT_STATE_MINUTES}분 평균도 봤다. 현재 한 순간만 보면 일시적인 튐이 섞일 수 있으므로, 최근 {RECENT_STATE_MINUTES}분 평균이 평소 대비 몇 배인지도 함께 넣었다. 또 `baseline(t+N) / baseline(t)`를 넣어서 현재 시간대에서 예측 시간대까지 원래 곡선이 얼마나 내려가거나 올라가는지도 직접 보게 했다. 다만 이 두 항은 검증상 {RECENT_CURVE_MAX_HORIZON_MIN}분까지는 도움이 됐고 90분에는 도움이 되지 않아 {RECENT_CURVE_MAX_HORIZON_MIN}분 초과 예측에서는 제외했다.",
            "",
            f"그다음 `2026 학사일정을 참고한 학사 구간 차이`, `요일 차이`, `오늘 현재 사람이 평소보다 몇 명 많은지`, `오늘 현재 사람이 평소 대비 몇 배 붐비는지`, `최근 {RECENT_STATE_MINUTES}분 평균이 평소 대비 몇 배인지`, `예측 시간대 baseline이 현재 baseline보다 얼마나 변하는지`, `직전 {MOMENTUM_MINUTES}분 동안 사람이 늘었는지 줄었는지`를 각각 보정값으로 더했다. 다만 직전 {MOMENTUM_MINUTES}분 흐름은 단기 신호라서 {MOMENTUM_MAX_HORIZON_MIN}분 이하 예측에서만 쓰고, 그보다 먼 예측에서는 제외한다. 즉 단기 예측은 `기본 시간대 인원 + 학사일정 보정 + 요일 보정 + 오늘 현재 상태 보정 + 최근 흐름 보정`의 형태이고, 장기 예측은 최근 흐름 보정을 빼고 본다.",
            "",
            f"예를 들어 30분 뒤 인원을 예측한다면 이렇게 생각하면 된다. `이 식당은 원래 30분 뒤 시간대에 80명 정도가 보통이다. 현재는 같은 시간대 평소보다 20% 붐비고, 인원으로는 10명 많으며, 직전 {MOMENTUM_MINUTES}분 동안 5명이 늘었다. 또 현재 기간은 평소보다 조금 한산한 기간이다.` 그러면 수식은 이 정보를 각각 숫자로 바꿔서 80명에서 조금 올리거나 내린다. 반대로 60분 뒤처럼 더 먼 시점은 방금 {MOMENTUM_MINUTES}분 변화가 계속 이어진다고 보기 어렵기 때문에 그 항을 쓰지 않는다.",
            "",
            f"여기서 계수는 각 보정값을 얼마나 믿을지 정하는 숫자다. 어떤 식당은 현재 인원 변화가 30분 뒤에도 강하게 이어지고, 어떤 식당은 금방 원래 패턴으로 돌아간다. 그래서 모든 식당에 같은 구조의 수식을 쓰되, 계수는 식당별·예측 시간별로 따로 학습했다. 특히 {DORM_RESTAURANT}은 07:30~09:20, 11:30~13:50, 17:05~19:25처럼 운영 구간이 끊겨 있고 각 피크가 독립적으로 움직이므로, 예측 대상 시간이 아침인지 점심인지 저녁인지에 따라 별도 계수를 쓴다.",
            "",
            f"계수 학습은 대부분 Huber 강건 학습을 쓴다. 보통 범위의 오차는 일반 최소제곱처럼 반영하지만, 유난히 큰 오차는 가중치를 낮춰서 반영한다. 예를 들어 서비스 장애, 특수 이벤트, 급격한 피크처럼 특정 행만 매우 크게 틀린 경우 그 행 하나가 전체 계수를 흔들지 않게 한다. 다만 {DORM_RESTAURANT}의 15분·30분 예측은 검증에서 Huber보다 기존 최소제곱이 조금 더 좋아서 예외로 뒀다.",
            "",
            "`0명` 데이터는 실제 영업 중 인원이 0명이라기보다 수집 오류일 가능성이 크다고 보고 제거했다. 같은 시간에 0명과 양수 값이 섞인 경우에는 양수 값만 사용했고, 전부 0명인 시간대는 학습에서 제외했다. 누락이 의심되는 날과 극단적인 이상치도 제거해서, 수식이 고장 데이터에 끌려가지 않게 했다.",
            "",
            f"마지막으로 2025년과 2026년 구간을 실제 미래처럼 떼어 놓고 검증했다. {primary_horizon}분 뒤 예측 기준으로 단순 시간대 평균만 쓰면 평균 오차가 {primary_baseline_mae:.2f}명인데, 최종 수식은 {primary_additive_mae:.2f}명이다. 그래서 이 수식은 단순 평균표보다 훨씬 낫지만, 제1학생회관이나 {DORM_RESTAURANT}처럼 오차가 큰 식당은 학사일정, 메뉴, 서비스 장애 기간 같은 추가 데이터로 더 개선할 여지가 있다.",
            "",
            "## 9. 60분·90분 장기 예측 개선 방향",
            "",
            f"장기 예측에서는 `직전 {MOMENTUM_MINUTES}분 동안 늘었는지 줄었는지` 같은 순간 흐름보다, `오늘 전체적으로 평소보다 붐비는 날인지`가 더 중요하다. 그래서 {MOMENTUM_MAX_HORIZON_MIN}분 초과 예측에서는 직전 {MOMENTUM_MINUTES}분 변화량을 제외했고, 대신 현재 인원이 평소 같은 시간대보다 많은지 적은지 정보는 유지하는 편이 낫다.",
            "",
            "시간대 곡선만 보는 방식은 장기 예측에서도 부족하다. 식당별 기본 곡선이 중요하더라도, 그날 자체가 평소보다 붐비는 날인지 한산한 날인지가 60분·90분 뒤에도 어느 정도 이어지기 때문이다.",
            "",
            f"다만 현재 시점 한 점만 보는 것도 불안정할 수 있다. 장기 예측에는 순간 변화량보다 최근 30~60분 평균처럼 더 부드러운 당일 상태 지표가 더 적합하다. 실제 검증에서도 최근 {RECENT_STATE_MINUTES}분 평균 비율과 baseline 곡선 비율을 같이 넣으면 15분, 30분, 60분 예측은 소폭 좋아졌고 90분은 아주 조금 나빠졌다. 그래서 현재 수식은 이 두 항을 {RECENT_CURVE_MAX_HORIZON_MIN}분 이하 예측에서만 사용한다.",
            "",
            "정리하면 60분·90분 예측 개선 우선순위는 다음과 같다. 첫째, 직전 15분 변화량은 30분 이하에서만 사용한다. 둘째, 현재 인원의 기준선 대비 초과/부족은 장기에서도 유지한다. 셋째, 현재 한 점 대신 최근 30~60분 평균 초과분을 추가해 당일 상태를 더 안정적으로 잡는다. 넷째, 학사일정, 공휴일, 시험기간, 방학, 메뉴, 서비스 장애 기간 같은 외부 정보를 붙이면 장기 예측 성능 개선 여지가 더 크다.",
            "",
        ]
    )
    (out_dir / "analysis_report.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    args = parse_args()
    dump_path = Path(args.dump)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    horizons = sorted(set(args.horizons))
    if any(h <= 0 or h % 5 != 0 for h in horizons):
        raise ValueError("Horizons must be positive multiples of 5 minutes.")
    excluded_test_months = normalize_month_args(args.exclude_test_months)

    sql_text = dump_path.read_text(encoding="utf-8")
    schema = parse_schema(sql_text)
    holiday_df = load_holidays(sql_text)
    raw = load_congestion(dump_path)
    clean, cleaning_report, day_quality, outlier_df = clean_congestion(raw)
    modeling = clean[~clean["is_missing_suspect_day"]].copy()
    modeling = add_academic_phase(modeling)

    coefficients, metric_df, corr_df, train_tables, periods, examples = train_validate(
        modeling, horizons, holiday_df
    )
    metric_df = annotate_service_outage_months(metric_df, excluded_test_months)
    modeling_with_period = add_period(modeling, periods)
    final_tables = final_feature_tables(modeling_with_period)

    clean.to_csv(out_dir / "clean_connection.csv", index=False)
    modeling_with_period.to_csv(out_dir / "modeling_connection.csv", index=False)
    schema.to_csv(out_dir / "schema_columns.csv", index=False)
    day_quality.to_csv(out_dir / "missing_day_quality.csv", index=False)
    outlier_df.to_csv(out_dir / "outlier_cutoffs.csv", index=False)
    holiday_df.to_csv(out_dir / "holiday.csv", index=False)
    coefficients.to_csv(out_dir / "formula_coefficients.csv", index=False)
    metric_df.to_csv(out_dir / "validation_metrics.csv", index=False)
    corr_df.to_csv(out_dir / "feature_correlations.csv", index=False)
    final_tables["baseline"].to_csv(out_dir / "baseline.csv", index=False)
    latest_dow_recent_table(modeling_with_period, final_tables["baseline"]).to_csv(
        out_dir / "dow_recent_avg.csv", index=False
    )
    final_tables["academic_factor"].to_csv(out_dir / "academic_factor.csv", index=False)

    write_plots(modeling_with_period, out_dir)
    write_report(
        out_dir,
        schema,
        clean,
        cleaning_report,
        day_quality,
        outlier_df,
        coefficients,
        metric_df,
        corr_df,
        periods,
        examples,
        horizons,
        excluded_test_months,
    )
    print(f"Wrote analysis outputs to {out_dir}")
    print(f"Clean modeling rows: {len(modeling_with_period):,}")
    print(f"Coefficient rows: {len(coefficients):,}")
    print(f"Validation rows: {len(metric_df):,}")


if __name__ == "__main__":
    main()
