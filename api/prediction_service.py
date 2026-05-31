from __future__ import annotations

import copy
from dataclasses import dataclass
from threading import RLock
from typing import Any

import numpy as np
import pandas as pd
from cachetools import TTLCache
from sqlalchemy import text

from scripts import analyze_congestion_formula as acf
from scripts import data_backend
from scripts import prediction_store


SUPPORTED_HORIZONS = (10, 20, 30, 60)
RECENT_OFFSETS = (0, 15, 30, 45, 60)

_SLOT_CACHE_MAXSIZE = 10000
_SLOT_CACHE_TTL_SEC = 4200
_PREDICT_CACHE_MAXSIZE = 512
_PREDICT_CACHE_TTL_SEC = 600


@dataclass(frozen=True)
class DBAssets:
    metadata: dict[str, Any]
    coefficients: pd.DataFrame
    weekday_table: pd.DataFrame
    academic_table: pd.DataFrame


def _scalar_meal_period(slot_min: int) -> str:
    return str(acf.meal_period_for_slot(pd.Series([slot_min])).iloc[0])


def _scalar_academic_phase(ts: pd.Timestamp) -> str:
    return str(acf.academic_phase_for_date(pd.Series([ts.date()])).iloc[0])


def _slot_min(ts: pd.Timestamp) -> int:
    return int(ts.hour * 60 + ts.minute)


def _clip_floor(value: float, floor: float = acf.RATIO_BASELINE_FLOOR) -> float:
    return max(float(value), float(floor))


class PredictionService:
    def __init__(
        self,
        table_name: str = "connection",
        model_key: str = prediction_store.MODEL_KEY,
    ) -> None:
        self.table_name = table_name
        self.model_key = model_key
        self._state_lock = RLock()
        self.engine = data_backend.build_engine()
        self._slot_cache: TTLCache = TTLCache(
            maxsize=_SLOT_CACHE_MAXSIZE, ttl=_SLOT_CACHE_TTL_SEC
        )
        self._slot_cache_hits = 0
        self._slot_cache_misses = 0
        self._predict_cache: TTLCache = TTLCache(
            maxsize=_PREDICT_CACHE_MAXSIZE, ttl=_PREDICT_CACHE_TTL_SEC
        )
        self._predict_cache_hits = 0
        self._predict_cache_misses = 0
        self._reload_assets()
        self._prewarm_connection()

    def _prewarm_connection(self) -> None:
        try:
            with self.engine.begin() as conn:
                conn.execute(text(f"SELECT 1 FROM `{self.table_name}` LIMIT 1"))
        except Exception:
            pass

    def _reload_assets(self) -> None:
        loaded = prediction_store.load_or_create_active_assets(
            self.engine,
            source="db",
            model_key=self.model_key,
        )
        self.assets = DBAssets(
            metadata=loaded["metadata"],
            coefficients=loaded["coefficients"],
            weekday_table=loaded["weekday_table"],
            academic_table=loaded["academic_table"],
        )
        holiday_df = loaded.get("holiday_df")
        if holiday_df is None:
            holiday_df = data_backend.load_holidays_from_db(self.engine)
        self.holiday_df = holiday_df
        self.holiday_dates = frozenset(
            self.holiday_df.loc[self.holiday_df["is_holiday"], "date"].tolist()
        )
        self.coeff_index = self.assets.coefficients.set_index(
            ["restaurant", "target_meal_period", "horizon_min"]
        ).sort_index()
        self.weekday_index = self.assets.weekday_table.set_index(
            ["restaurant", "dow", "slot_min"]
        ).sort_index()
        self.academic_index = self.assets.academic_table.set_index(
            ["restaurant", "academic_phase"]
        ).sort_index()

    def _clear_caches(self) -> None:
        self._slot_cache.clear()
        self._slot_cache_hits = 0
        self._slot_cache_misses = 0
        self._predict_cache.clear()
        self._predict_cache_hits = 0
        self._predict_cache_misses = 0

    def cache_info(self) -> dict[str, Any]:
        return {
            "slot_cache": {
                "hits": self._slot_cache_hits,
                "misses": self._slot_cache_misses,
                "currsize": len(self._slot_cache),
                "maxsize": self._slot_cache.maxsize,
                "ttl_sec": self._slot_cache.ttl,
            },
            "prediction_cache": {
                "hits": self._predict_cache_hits,
                "misses": self._predict_cache_misses,
                "currsize": len(self._predict_cache),
                "maxsize": self._predict_cache.maxsize,
                "ttl_sec": self._predict_cache.ttl,
            },
        }

    def refresh_model(
        self,
        source: str = "db",
        train_end: str | None = None,
    ) -> dict[str, Any]:
        resolved_train_end = pd.Timestamp(train_end) if train_end else None
        with self._state_lock:
            assets = prediction_store.persist_new_active_model(
                self.engine,
                source=source,
                model_key=self.model_key,
                train_end=resolved_train_end,
            )
            self._reload_assets()
            self._clear_caches()
        return {
            "status": "ok",
            "message": "model refreshed and caches cleared",
            "metadata": assets["metadata"],
            "cache_info": self.cache_info(),
        }

    def health(self) -> dict[str, Any]:
        return {
            "status": "ok",
            "model_key": self.model_key,
            "model_variant": self.assets.metadata.get("variant"),
            "active_model_version_id": self.assets.metadata.get("id"),
            "table_name": self.table_name,
            "supported_horizons": list(SUPPORTED_HORIZONS),
            "cache_info": self.cache_info(),
        }

    def model_info(self) -> dict[str, Any]:
        metadata = self.assets.metadata
        return {
            "model_key": self.model_key,
            "active_model_version_id": metadata.get("id"),
            "model_variant": metadata.get("variant"),
            "model_label": metadata.get("label"),
            "version_tag": metadata.get("version_tag"),
            "supported_horizons": metadata.get("supported_horizons", list(SUPPORTED_HORIZONS)),
            "trained_start_at": metadata.get("trained_start_at"),
            "trained_end_exclusive": metadata.get("trained_end_exclusive"),
            "source_data_end_at": metadata.get("source_data_end_at"),
        }

    _SLOT_SETTLE = pd.Timedelta(minutes=5)

    def _fetch_slots(
        self, restaurant: str, slot_timestamps: list[pd.Timestamp]
    ) -> dict[pd.Timestamp, float]:
        if not slot_timestamps:
            return {}
        min_ts = min(slot_timestamps)
        max_ts = max(slot_timestamps)
        query = text(
            f"""
            SELECT
              connection_id,
              connected,
              restaurant,
              time AS raw_time
            FROM `{self.table_name}`
            WHERE restaurant = :restaurant
              AND time >= :start_ts
              AND time <= :end_ts
            """
        )
        with self.engine.begin() as conn:
            raw = pd.read_sql(
                query,
                conn,
                params={
                    "restaurant": restaurant,
                    "start_ts": min_ts.to_pydatetime(),
                    "end_ts": max_ts.to_pydatetime(),
                },
            )
        if raw.empty:
            return {}
        frame = data_backend._coerce_connection_frame(raw, self.table_name)
        needed = set(slot_timestamps)
        frame = frame[frame["timestamp"].isin(needed)]
        if frame.empty:
            return {}
        result: dict[pd.Timestamp, float] = {}
        for ts, group in frame.groupby("timestamp"):
            positive = group[group["connected"] > 0]["connected"]
            if not positive.empty:
                result[pd.Timestamp(ts)] = float(positive.median())
        return result

    def _query_recent_counts(
        self, restaurant: str, observed_at: pd.Timestamp
    ) -> dict[pd.Timestamp, float]:
        now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
        result: dict[pd.Timestamp, float] = {}
        uncached: list[pd.Timestamp] = []
        for offset in RECENT_OFFSETS:
            if offset == 0:
                continue
            slot_ts = observed_at - pd.Timedelta(minutes=offset)
            cache_key = (restaurant, slot_ts.isoformat())
            if cache_key in self._slot_cache:
                self._slot_cache_hits += 1
                cached = self._slot_cache[cache_key]
                if cached is not None:
                    result[slot_ts] = cached
            else:
                self._slot_cache_misses += 1
                uncached.append(slot_ts)

        if uncached:
            fetched = self._fetch_slots(restaurant, uncached)
            for slot_ts in uncached:
                value = fetched.get(slot_ts)
                if value is not None:
                    result[slot_ts] = value
                if (now - slot_ts) >= self._SLOT_SETTLE:
                    self._slot_cache[(restaurant, slot_ts.isoformat())] = value
        return result

    def _weekday_baseline(self, restaurant: str, dow: int, slot_min: int) -> float:
        key = (restaurant, int(dow), int(slot_min))
        try:
            value = self.weekday_index.loc[key, "dow_recent_avg_target_fixed"]
        except KeyError as exc:
            raise KeyError(f"Missing weekday baseline for {key}") from exc
        if isinstance(value, pd.Series):
            value = value.iloc[0]
        return float(value)

    def _academic_factor(self, restaurant: str, academic_phase: str) -> float:
        key = (restaurant, academic_phase)
        try:
            value = self.academic_index.loc[key, "academic_factor"]
        except KeyError:
            return 1.0
        if isinstance(value, pd.Series):
            value = value.iloc[0]
        return float(value)

    def _holiday_flag(self, target_timestamp: pd.Timestamp) -> bool:
        return target_timestamp.date() in self.holiday_dates

    def _predict_impl(
        self,
        restaurant: str,
        observed_at: pd.Timestamp,
        current_count: float,
        horizons: tuple[int, ...],
        debug: bool,
    ) -> dict[str, Any]:
        current_slot = _slot_min(observed_at)
        current_dow = int(observed_at.dayofweek)
        academic_phase = _scalar_academic_phase(observed_at)
        academic_factor = self._academic_factor(restaurant, academic_phase)
        baseline_current = self._weekday_baseline(restaurant, current_dow, current_slot)
        recent_from_db = self._query_recent_counts(restaurant, observed_at)
        recent_counts: dict[int, float] = {0: float(current_count)}
        for offset in RECENT_OFFSETS:
            if offset == 0:
                continue
            lookup_ts = observed_at - pd.Timedelta(minutes=offset)
            if lookup_ts in recent_from_db:
                recent_counts[offset] = float(recent_from_db[lookup_ts])

        results: list[dict[str, Any]] = []
        for horizon in horizons:
            if horizon not in SUPPORTED_HORIZONS:
                raise ValueError(f"Unsupported horizon: {horizon}")

            target_timestamp = observed_at + pd.Timedelta(minutes=horizon)
            target_slot = _slot_min(target_timestamp)
            target_dow = int(target_timestamp.dayofweek)
            target_meal_period = _scalar_meal_period(target_slot)

            coeff_key = (restaurant, target_meal_period, int(horizon))
            try:
                coeff_row = self.coeff_index.loc[coeff_key]
            except KeyError as exc:
                raise KeyError(f"Missing coefficients for {coeff_key}") from exc
            if isinstance(coeff_row, pd.DataFrame):
                coeff_row = coeff_row.iloc[0]

            baseline_target = self._weekday_baseline(restaurant, target_dow, target_slot)
            recent_baselines: list[float] = []
            recent_values: list[float] = []
            for offset in RECENT_OFFSETS:
                lookup_slot = (current_slot - offset) % (24 * 60)
                recent_baselines.append(self._weekday_baseline(restaurant, current_dow, lookup_slot))
                if offset in recent_counts:
                    recent_values.append(recent_counts[offset])
            recent_count_avg = float(np.mean(recent_values)) if recent_values else float(current_count)
            recent_baseline_avg = float(np.mean(recent_baselines))

            current_abs_delta = float(current_count) - baseline_current
            today_ratio_delta_scaled = baseline_target * (
                float(current_count) / _clip_floor(baseline_current) - 1.0
            )
            recent_state_ratio_delta_scaled = baseline_target * (
                recent_count_avg / _clip_floor(recent_baseline_avg) - 1.0
            )
            baseline_curve_ratio_delta = baseline_target / _clip_floor(baseline_current) - 1.0

            target_is_weekday_holiday = self._holiday_flag(target_timestamp) and target_timestamp.dayofweek < 5
            weekday_holiday = (
                float(coeff_row["holiday_beta"]) * baseline_target
                if target_is_weekday_holiday
                else 0.0
            )

            components = {
                "intercept": float(coeff_row["coeff_intercept"]),
                "baseline": float(coeff_row["coeff_baseline"]) * baseline_target,
                "academic": float(coeff_row["coeff_academic"]) * baseline_target * (academic_factor - 1.0),
                "today_abs": float(coeff_row["coeff_today_abs"]) * current_abs_delta,
                "today_ratio": float(coeff_row["coeff_today_ratio"]) * today_ratio_delta_scaled,
                "recent_state": float(coeff_row["coeff_recent_state"]) * recent_state_ratio_delta_scaled,
                "baseline_curve": float(coeff_row["coeff_baseline_curve"]) * baseline_curve_ratio_delta,
                "weekday_holiday": weekday_holiday,
            }
            prediction = max(0.0, float(sum(components.values())))

            item = {
                "horizon_min": int(horizon),
                "target_timestamp": target_timestamp.isoformat(),
                "prediction": round(prediction, 1),
            }
            if debug:
                item["components"] = {key: round(value, 4) for key, value in components.items()}
                item["features"] = {
                    "academic_phase": academic_phase,
                    "academic_factor": round(float(academic_factor), 6),
                    "baseline_current": round(float(baseline_current), 4),
                    "baseline_target": round(float(baseline_target), 4),
                    "recent_count_avg": round(float(recent_count_avg), 4),
                    "recent_baseline_avg": round(float(recent_baseline_avg), 4),
                    "current_abs_delta": round(float(current_abs_delta), 4),
                    "today_ratio_delta_scaled": round(float(today_ratio_delta_scaled), 4),
                    "recent_state_ratio_delta_scaled": round(float(recent_state_ratio_delta_scaled), 4),
                    "baseline_curve_ratio_delta": round(float(baseline_curve_ratio_delta), 6),
                    "target_weekday_holiday": bool(target_is_weekday_holiday),
                }
            results.append(item)

        return {
            "model_key": self.model_key,
            "active_model_version_id": self.assets.metadata.get("id"),
            "model_variant": self.assets.metadata.get("variant"),
            "restaurant": restaurant,
            "observed_at": observed_at.isoformat(),
            "results": results,
        }

    def predict(
        self,
        restaurant: str,
        observed_at: pd.Timestamp,
        current_count: float,
        horizons: list[int],
        debug: bool = False,
    ) -> dict[str, Any]:
        ts = pd.Timestamp(observed_at)
        observed_at = ts.tz_localize(None) if ts.tzinfo else ts
        normalized_horizons = tuple(sorted(set(horizons)))
        cache_key = (
            restaurant,
            observed_at.isoformat(),
            float(current_count),
            normalized_horizons,
            debug,
        )
        with self._state_lock:
            cached = self._predict_cache.get(cache_key)
            if cached is not None:
                self._predict_cache_hits += 1
                return copy.deepcopy(cached)
            self._predict_cache_misses += 1
            result = self._predict_impl(
                restaurant,
                observed_at,
                float(current_count),
                normalized_horizons,
                debug,
            )
            self._predict_cache[cache_key] = result
            return copy.deepcopy(result)
