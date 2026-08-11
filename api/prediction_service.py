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
from scripts import build_final_a3_2025_weekday as trainer
from scripts import data_backend
from scripts import prediction_store


SUPPORTED_HORIZONS = (10, 20, 30, 60)
RECENT_OFFSETS = (0, 15, 30, 45, 60)

SERVICE_TZ = "Asia/Seoul"

# 학습 파이프라인(acf.clean_congestion)은 관측치를 5분 슬롯으로 반올림한 뒤
# 집계한다. 따라서 요일표의 slot_min은 전부 5의 배수이고, 서빙도 같은 격자에
# 스냅하지 않으면 기준선/계수 조회가 어긋난다.
SLOT_ROUND = "5min"
# 5분 반올림 경계(±2.5분)에 걸친 원본 행까지 읽어오기 위한 여유.
_SLOT_QUERY_PAD = pd.Timedelta(minutes=3)

# 상승 구간 캐리오버 클립. 학습 시 trainer.targeted_design_matrix가 적용하는
# 값과 반드시 동일해야 한다 (자른 피처로 적합한 계수에 안 자른 피처를 먹이면
# 상승 구간에서 과대예측이 난다).
_RISING_TODAY_RATIO_UPPER = trainer.RISING_CURRENT_RATIO_CLIP_UPPER
_RISING_RECENT_STATE_UPPER = trainer.RISING_RECENT_STATE_RATIO_UPPER
_BASELINE_TARGET_EPS = 1e-9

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


def _snap_slot(ts: pd.Timestamp) -> pd.Timestamp:
    """관측 시각을 학습과 동일한 5분 격자에 맞춘다."""
    return ts.round(SLOT_ROUND)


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
        self.known_restaurants = frozenset(
            self.assets.weekday_table["restaurant"].astype(str).unique().tolist()
        )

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
        # 5분 반올림 경계에 걸친 행까지 잡히도록 범위를 살짝 넓혀 읽는다.
        min_ts = min(slot_timestamps) - _SLOT_QUERY_PAD
        max_ts = max(slot_timestamps) + _SLOT_QUERY_PAD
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
        frame = frame.dropna(subset=["timestamp", "connected"])
        frame = frame[frame["connected"] > 0]
        if frame.empty:
            return {}
        # 학습(acf.clean_congestion)과 동일한 2단계 집계:
        #   1) 완전히 같은 시각의 중복 행 → median
        #   2) 5분 슬롯으로 반올림 → 다시 median
        # 원본 time을 그대로 매칭하면 초 단위 오차 때문에 거의 항상 빈다.
        exact = frame.groupby("timestamp", as_index=False)["connected"].median()
        exact["slot_ts"] = exact["timestamp"].dt.round(SLOT_ROUND)
        exact = exact[exact["slot_ts"].isin(set(slot_timestamps))]
        if exact.empty:
            return {}
        rounded = exact.groupby("slot_ts")["connected"].median()
        return {pd.Timestamp(ts): float(value) for ts, value in rounded.items()}

    def _query_recent_counts(
        self, restaurant: str, observed_at: pd.Timestamp
    ) -> dict[pd.Timestamp, float]:
        now = pd.Timestamp.now(tz=SERVICE_TZ).tz_localize(None)
        result: dict[pd.Timestamp, float] = {}
        uncached: list[pd.Timestamp] = []
        for offset in RECENT_OFFSETS:
            if offset == 0:
                continue
            slot_ts = _snap_slot(observed_at - pd.Timedelta(minutes=offset))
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

    def _weekday_baseline(self, restaurant: str, dow: int, slot_min: int) -> float | None:
        """요일표 기준선. 해당 슬롯이 없으면 None.

        학습 데이터의 운영시간 밖 슬롯은 요일표에 아예 없다. 예외를 던지면
        개점 직후처럼 60분 전 슬롯이 비는 정상 상황에서 요청 전체가 죽으므로,
        학습 쪽(NaN을 평균에서 제외)과 동일하게 결측으로 다룬다.
        """
        key = (restaurant, int(dow), int(slot_min))
        try:
            value = self.weekday_index.loc[key, "dow_recent_avg_target_fixed"]
        except KeyError:
            return None
        if isinstance(value, pd.Series):
            value = value.iloc[0]
        value = float(value)
        return value if np.isfinite(value) else None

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

    REASON_NO_CURRENT_BASELINE = "no_baseline_for_current_slot"
    REASON_NO_TARGET_BASELINE = "no_baseline_for_target_slot"
    REASON_NO_COEFFICIENTS = "no_coefficients_for_target_meal_period"

    @staticmethod
    def _unavailable_item(
        target_timestamp: pd.Timestamp, horizon: int, reason: str
    ) -> dict[str, Any]:
        return {
            "horizon_min": int(horizon),
            "target_timestamp": target_timestamp.isoformat(),
            "prediction": None,
            "status": "unavailable",
            "unavailable_reason": reason,
        }

    def _envelope(
        self,
        restaurant: str,
        observed_at: pd.Timestamp,
        results: list[dict[str, Any]],
        data_quality: dict[str, Any],
    ) -> dict[str, Any]:
        return {
            "model_key": self.model_key,
            "active_model_version_id": self.assets.metadata.get("id"),
            "model_variant": self.assets.metadata.get("variant"),
            "restaurant": restaurant,
            "observed_at": observed_at.isoformat(),
            "data_quality": data_quality,
            "results": results,
        }

    def _predict_impl(
        self,
        restaurant: str,
        observed_at: pd.Timestamp,
        current_count: float | None,
        horizons: tuple[int, ...],
        debug: bool,
    ) -> dict[str, Any]:
        for horizon in horizons:
            if horizon not in SUPPORTED_HORIZONS:
                raise ValueError(f"Unsupported horizon: {horizon}")
        if restaurant not in self.known_restaurants:
            raise KeyError(f"Unknown restaurant: {restaurant}")

        current_slot = _slot_min(observed_at)
        current_dow = int(observed_at.dayofweek)
        academic_phase = _scalar_academic_phase(observed_at)
        academic_factor = self._academic_factor(restaurant, academic_phase)
        baseline_current = self._weekday_baseline(restaurant, current_dow, current_slot)

        data_quality: dict[str, Any] = {
            "current_count_source": "observed" if current_count is not None else "baseline_fallback",
            "recent_slots_expected": len(RECENT_OFFSETS),
            "recent_slots_used": 0,
        }

        if baseline_current is None:
            # 현재 슬롯이 요일표에 없다 = 학습 데이터 기준 미운영 시간대.
            data_quality["current_count_source"] = "unused"
            return self._envelope(
                restaurant,
                observed_at,
                [
                    self._unavailable_item(
                        observed_at + pd.Timedelta(minutes=horizon),
                        horizon,
                        self.REASON_NO_CURRENT_BASELINE,
                    )
                    for horizon in horizons
                ],
                data_quality,
            )

        # 현재값이 없으면 "평소와 같다"로 둔다. today_abs / today_ratio 항이
        # 정확히 0이 되어 기준선 예측으로 수렴한다. 0으로 채우면 두 항이 함께
        # 음수로 밀어서 예측이 0에 붙어버린다.
        current_is_observed = current_count is not None
        effective_current = (
            float(current_count) if current_is_observed else baseline_current
        )

        recent_from_db = self._query_recent_counts(restaurant, observed_at)
        recent_counts: dict[int, float] = {0: effective_current}
        for offset in RECENT_OFFSETS:
            if offset == 0:
                continue
            lookup_ts = _snap_slot(observed_at - pd.Timedelta(minutes=offset))
            if lookup_ts in recent_from_db:
                recent_counts[offset] = float(recent_from_db[lookup_ts])

        # 분자(실측)와 분모(기준선)를 같은 오프셋 집합에서만 뽑는다. 한쪽이라도
        # 결측인 오프셋은 양쪽에서 함께 제외해야 비율이 학습 때와 같은 의미를
        # 갖는다. 짝을 맞추지 않으면 상승 구간에서 "현재값 1개 / 지난 1시간
        # 기준선 평균"이 되어 이 항이 시간대 곡선을 한 번 더 세게 된다.
        recent_values: list[float] = []
        recent_baselines: list[float] = []
        for offset in RECENT_OFFSETS:
            if offset not in recent_counts:
                continue
            lookup_slot = (current_slot - offset) % (24 * 60)
            lookup_baseline = self._weekday_baseline(restaurant, current_dow, lookup_slot)
            if lookup_baseline is None:
                continue
            recent_values.append(recent_counts[offset])
            recent_baselines.append(lookup_baseline)
        data_quality["recent_slots_used"] = len(recent_values)

        recent_count_avg = float(np.mean(recent_values)) if recent_values else effective_current
        recent_baseline_avg = (
            float(np.mean(recent_baselines)) if recent_baselines else baseline_current
        )

        results: list[dict[str, Any]] = []
        for horizon in horizons:
            target_timestamp = observed_at + pd.Timedelta(minutes=horizon)
            target_slot = _slot_min(target_timestamp)
            target_dow = int(target_timestamp.dayofweek)
            target_meal_period = _scalar_meal_period(target_slot)

            baseline_target = self._weekday_baseline(restaurant, target_dow, target_slot)
            if baseline_target is None:
                results.append(
                    self._unavailable_item(
                        target_timestamp, horizon, self.REASON_NO_TARGET_BASELINE
                    )
                )
                continue

            coeff_key = (restaurant, target_meal_period, int(horizon))
            try:
                coeff_row = self.coeff_index.loc[coeff_key]
            except KeyError:
                results.append(
                    self._unavailable_item(
                        target_timestamp, horizon, self.REASON_NO_COEFFICIENTS
                    )
                )
                continue
            if isinstance(coeff_row, pd.DataFrame):
                coeff_row = coeff_row.iloc[0]

            # 상승 구간에서만 캐리오버를 자른다 (학습과 동일).
            rising = baseline_target > baseline_current

            # 현재값을 모르면 비율은 중립(1.0)이어야 한다. baseline_current가 1보다
            # 작은 한산한 슬롯에서 effective_current/clip(...)을 그대로 쓰면 1이 아닌
            # 값이 나와, 모른다고 했는데 음수 보정이 들어간다.
            today_ratio = (
                effective_current / _clip_floor(baseline_current)
                if current_is_observed
                else 1.0
            )
            if rising and trainer.use_rising_current_ratio_clip(horizon):
                today_ratio = min(today_ratio, _RISING_TODAY_RATIO_UPPER)
            today_ratio_delta_scaled = baseline_target * (today_ratio - 1.0)

            if baseline_target > _BASELINE_TARGET_EPS:
                recent_ratio = recent_count_avg / _clip_floor(recent_baseline_avg)
            else:
                recent_ratio = 1.0
            if rising and trainer.use_rising_recent_state_clip(horizon):
                recent_ratio = min(recent_ratio, _RISING_RECENT_STATE_UPPER)
            recent_state_ratio_delta_scaled = baseline_target * (recent_ratio - 1.0)

            current_abs_delta = effective_current - baseline_current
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
            # 학습은 선형부를 0으로 자른 뒤 공휴일 보정을 더하고 다시 자른다
            # (fit_predict_group_targeted → apply_weekday_holiday_residual).
            linear = float(sum(v for k, v in components.items() if k != "weekday_holiday"))
            prediction = max(0.0, max(0.0, linear) + weekday_holiday)

            item = {
                "horizon_min": int(horizon),
                "target_timestamp": target_timestamp.isoformat(),
                "prediction": round(prediction, 1),
                "status": "ok",
            }
            if debug:
                item["components"] = {key: round(value, 4) for key, value in components.items()}
                item["features"] = {
                    "academic_phase": academic_phase,
                    "academic_factor": round(float(academic_factor), 6),
                    "baseline_current": round(float(baseline_current), 4),
                    "baseline_target": round(float(baseline_target), 4),
                    "effective_current_count": round(float(effective_current), 4),
                    "recent_count_avg": round(float(recent_count_avg), 4),
                    "recent_baseline_avg": round(float(recent_baseline_avg), 4),
                    "current_abs_delta": round(float(current_abs_delta), 4),
                    "today_ratio": round(float(today_ratio), 6),
                    "today_ratio_delta_scaled": round(float(today_ratio_delta_scaled), 4),
                    "recent_ratio": round(float(recent_ratio), 6),
                    "recent_state_ratio_delta_scaled": round(float(recent_state_ratio_delta_scaled), 4),
                    "baseline_curve_ratio_delta": round(float(baseline_curve_ratio_delta), 6),
                    "rising_segment": bool(rising),
                    "target_weekday_holiday": bool(target_is_weekday_holiday),
                }
            results.append(item)

        return self._envelope(restaurant, observed_at, results, data_quality)

    def predict(
        self,
        restaurant: str,
        observed_at: pd.Timestamp,
        current_count: float | None,
        horizons: list[int],
        debug: bool = False,
    ) -> dict[str, Any]:
        ts = pd.Timestamp(observed_at)
        if ts.tzinfo is not None:
            # 오프셋을 그냥 떼면 UTC("...Z")로 들어온 요청이 9시간 어긋난다.
            ts = ts.tz_convert(SERVICE_TZ).tz_localize(None)
        snapped = _snap_slot(ts)
        normalized_horizons = tuple(sorted({int(h) for h in horizons}))
        resolved_count = float(current_count) if current_count is not None else None
        cache_key = (
            restaurant,
            snapped.isoformat(),
            resolved_count,
            normalized_horizons,
            debug,
        )
        with self._state_lock:
            cached = self._predict_cache.get(cache_key)
            if cached is not None:
                self._predict_cache_hits += 1
                result = copy.deepcopy(cached)
            else:
                self._predict_cache_misses += 1
                computed = self._predict_impl(
                    restaurant,
                    snapped,
                    resolved_count,
                    normalized_horizons,
                    debug,
                )
                self._predict_cache[cache_key] = computed
                result = copy.deepcopy(computed)
        # 캐시 키는 스냅된 슬롯 기준이므로, 요청 원본 시각은 캐시 밖에서 붙인다.
        result["observed_at_input"] = ts.isoformat()
        return result
