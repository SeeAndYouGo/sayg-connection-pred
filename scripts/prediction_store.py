#!/usr/bin/env python3
"""Persist and load prediction model assets from MySQL tables."""

from __future__ import annotations

import json
import pickle
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from sqlalchemy import text

try:
    from . import build_operational_a3_bundle as op_bundle
    from . import data_backend
    from . import run_simplified_formula_review as review
    from .build_final_a3_dow_baseline_lean import FINAL_LABEL, FINAL_VARIANT
except ImportError:
    import build_operational_a3_bundle as op_bundle
    import data_backend
    import run_simplified_formula_review as review
    from build_final_a3_dow_baseline_lean import FINAL_LABEL, FINAL_VARIANT


MODEL_KEY = "cafeteria_congestion_prediction"
_ASSET_CACHE_DIR = Path("analysis_outputs_simplified_review/_asset_cache")
_ACTIVE_POINTER = _ASSET_CACHE_DIR / "active.txt"
_ASSET_CACHE_KEEP = 3


def _asset_cache_path(version_id: int) -> Path:
    return _ASSET_CACHE_DIR / f"v{version_id}.pkl"


def _save_asset_cache(
    version_id: int, payload: dict[str, Any], holiday_df: pd.DataFrame
) -> None:
    _ASSET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = _asset_cache_path(version_id)
    bundle = {**payload, "holiday_df": holiday_df}
    tmp_path = path.with_suffix(".pkl.tmp")
    with tmp_path.open("wb") as f:
        pickle.dump(bundle, f, protocol=pickle.HIGHEST_PROTOCOL)
    tmp_path.replace(path)


def _load_asset_cache(version_id: int) -> dict[str, Any] | None:
    path = _asset_cache_path(version_id)
    if not path.exists():
        return None
    try:
        with path.open("rb") as f:
            return pickle.load(f)
    except Exception:
        return None


def _read_active_pointer() -> int | None:
    if not _ACTIVE_POINTER.exists():
        return None
    try:
        return int(_ACTIVE_POINTER.read_text().strip())
    except Exception:
        return None


def _write_active_pointer(version_id: int) -> None:
    _ASSET_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tmp = _ACTIVE_POINTER.with_suffix(".txt.tmp")
    tmp.write_text(str(version_id))
    tmp.replace(_ACTIVE_POINTER)


def _prune_old_asset_caches(active_version_id: int, keep: int = _ASSET_CACHE_KEEP) -> None:
    if not _ASSET_CACHE_DIR.exists():
        return
    versions: list[tuple[int, Path]] = []
    for path in _ASSET_CACHE_DIR.glob("v*.pkl"):
        stem = path.stem
        if not stem.startswith("v"):
            continue
        try:
            vid = int(stem[1:])
        except ValueError:
            continue
        versions.append((vid, path))
    versions.sort(key=lambda item: item[0], reverse=True)
    keep_ids = {active_version_id}
    for vid, _ in versions:
        if len(keep_ids) >= keep:
            break
        keep_ids.add(vid)
    for vid, path in versions:
        if vid in keep_ids:
            continue
        try:
            path.unlink()
        except OSError:
            pass


def active_model_version_id(engine, model_key: str = MODEL_KEY) -> int | None:
    query = text(
        """
        SELECT active_model_version_id
        FROM prediction_model_registry
        WHERE model_key = :model_key
        """
    )
    with engine.begin() as conn:
        row = conn.execute(query, {"model_key": model_key}).mappings().first()
    if row is None:
        return None
    return int(row["active_model_version_id"])


def load_assets_from_db(engine, model_key: str = MODEL_KEY) -> dict[str, Any] | None:
    version_id = active_model_version_id(engine, model_key)
    if version_id is None:
        return None

    with engine.begin() as conn:
        version = conn.execute(
            text(
                """
                SELECT *
                FROM prediction_model_versions
                WHERE id = :id
                """
            ),
            {"id": version_id},
        ).mappings().first()
        if version is None:
            return None
        coefficients = pd.read_sql(
            text(
                """
                SELECT *
                FROM prediction_coefficients
                WHERE model_version_id = :id
                """
            ),
            conn,
            params={"id": version_id},
        )
        weekday_table = pd.read_sql(
            text(
                """
                SELECT restaurant, dow, slot_min, baseline_count AS dow_recent_avg_target_fixed
                FROM prediction_weekday_baseline
                WHERE model_version_id = :id
                """
            ),
            conn,
            params={"id": version_id},
        )
        academic_table = pd.read_sql(
            text(
                """
                SELECT restaurant, academic_phase, academic_factor
                FROM prediction_academic_factor
                WHERE model_version_id = :id
                """
            ),
            conn,
            params={"id": version_id},
        )

    metadata = {
        "id": version_id,
        "model_key": version["model_key"],
        "version_tag": version["version_tag"],
        "variant": version["formula_variant"],
        "label": version["label"],
        "trained_start_at": str(version["trained_start_at"]),
        "trained_end_exclusive": str(version["trained_end_exclusive"]),
        "source_data_end_at": str(version["source_data_end_at"]) if version["source_data_end_at"] is not None else None,
        "supported_horizons": json.loads(version["supported_horizons_json"])
        if isinstance(version["supported_horizons_json"], str)
        else version["supported_horizons_json"],
        "note": version["note"],
        "created_at": str(version["created_at"]),
    }
    return {
        "metadata": metadata,
        "coefficients": coefficients,
        "weekday_table": weekday_table,
        "academic_table": academic_table,
    }


def _next_version_tag() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def persist_new_active_model(
    engine,
    source: str = "db",
    model_key: str = MODEL_KEY,
    train_end: pd.Timestamp | None = None,
) -> dict[str, Any]:
    resolved_train_end = op_bundle.resolve_train_end(str(train_end) if train_end is not None else None)
    modeling, holiday_df, source_meta = data_backend.load_modeling_dataset(source=source)
    train_raw, fixed_table, academic_table, blocks = op_bundle.build_training_frames(
        modeling,
        holiday_df,
        resolved_train_end,
    )
    coefficients = op_bundle.fit_operational_coefficients(blocks)

    version_tag = _next_version_tag()
    note = (
        "Auto-generated active prediction model. "
        "Built from DB-backed training data and stored in prediction_* tables."
    )
    supported_horizons_json = json.dumps(list(review.HORIZONS))

    with engine.begin() as conn:
        result = conn.execute(
            text(
                """
                INSERT INTO prediction_model_versions (
                  model_key,
                  version_tag,
                  formula_variant,
                  label,
                  trained_start_at,
                  trained_end_exclusive,
                  source_data_end_at,
                  supported_horizons_json,
                  note
                ) VALUES (
                  :model_key,
                  :version_tag,
                  :formula_variant,
                  :label,
                  :trained_start_at,
                  :trained_end_exclusive,
                  :source_data_end_at,
                  :supported_horizons_json,
                  :note
                )
                """
            ),
            {
                "model_key": model_key,
                "version_tag": version_tag,
                "formula_variant": FINAL_VARIANT,
                "label": FINAL_LABEL,
                "trained_start_at": train_raw["timestamp"].min().to_pydatetime(),
                "trained_end_exclusive": resolved_train_end.to_pydatetime(),
                "source_data_end_at": modeling["timestamp"].max().to_pydatetime(),
                "supported_horizons_json": supported_horizons_json,
                "note": note,
            },
        )
        model_version_id = int(result.lastrowid)

        coeff_rows = coefficients.copy()
        coeff_rows["model_version_id"] = model_version_id
        coeff_rows[
            [
                "model_version_id",
                "restaurant",
                "target_meal_period",
                "horizon_min",
                "train_observations",
                "coeff_intercept",
                "coeff_baseline",
                "coeff_academic",
                "coeff_dow",
                "coeff_today_abs",
                "coeff_today_ratio",
                "coeff_recent_state",
                "coeff_baseline_curve",
                "coeff_momentum",
                "holiday_beta",
                "phase_residual_count",
            ]
        ].to_sql(
            "prediction_coefficients",
            conn,
            if_exists="append",
            index=False,
            method="multi",
        )

        weekday_rows = fixed_table.rename(
            columns={"dow_recent_avg_target_fixed": "baseline_count"}
        ).copy()
        weekday_rows["model_version_id"] = model_version_id
        weekday_rows[
            ["model_version_id", "restaurant", "dow", "slot_min", "baseline_count"]
        ].to_sql(
            "prediction_weekday_baseline",
            conn,
            if_exists="append",
            index=False,
            method="multi",
        )

        academic_rows = academic_table.copy()
        academic_rows["model_version_id"] = model_version_id
        academic_rows[
            ["model_version_id", "restaurant", "academic_phase", "academic_factor"]
        ].to_sql(
            "prediction_academic_factor",
            conn,
            if_exists="append",
            index=False,
            method="multi",
        )

        conn.execute(
            text(
                """
                INSERT INTO prediction_model_registry (
                  model_key,
                  active_model_version_id
                ) VALUES (
                  :model_key,
                  :active_model_version_id
                )
                ON DUPLICATE KEY UPDATE
                  active_model_version_id = VALUES(active_model_version_id),
                  updated_at = CURRENT_TIMESTAMP
                """
            ),
            {
                "model_key": model_key,
                "active_model_version_id": model_version_id,
            },
        )

    result = {
        "metadata": {
            "id": model_version_id,
            "model_key": model_key,
            "version_tag": version_tag,
            "variant": FINAL_VARIANT,
            "label": FINAL_LABEL,
            "trained_start_at": str(train_raw["timestamp"].min()),
            "trained_end_exclusive": str(resolved_train_end),
            "source_data_end_at": str(modeling["timestamp"].max()),
            "supported_horizons": list(review.HORIZONS),
            "note": note,
            "source_meta": source_meta,
        },
        "coefficients": coefficients,
        "weekday_table": fixed_table,
        "academic_table": academic_table,
    }
    _save_asset_cache(model_version_id, result, holiday_df)
    _write_active_pointer(model_version_id)
    _prune_old_asset_caches(model_version_id)
    return result


def load_or_create_active_assets(
    engine,
    source: str = "db",
    model_key: str = MODEL_KEY,
) -> dict[str, Any]:
    pointer_id = _read_active_pointer()
    if pointer_id is not None:
        cached = _load_asset_cache(pointer_id)
        if cached is not None:
            return cached

    version_id = active_model_version_id(engine, model_key)
    if version_id is not None:
        cached = _load_asset_cache(version_id)
        if cached is not None:
            _write_active_pointer(version_id)
            return cached
        assets = load_assets_from_db(engine, model_key=model_key)
        if assets is not None:
            holiday_df = data_backend.load_holidays_from_db(engine)
            version_id = assets["metadata"]["id"]
            _save_asset_cache(version_id, assets, holiday_df)
            _write_active_pointer(version_id)
            return {**assets, "holiday_df": holiday_df}
    return persist_new_active_model(engine, source=source, model_key=model_key)
