#!/usr/bin/env python3
"""Shared data-loading helpers for dump-based and DB-based congestion workflows."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import quote_plus

import pandas as pd
from sqlalchemy import create_engine, text

try:
    from . import analyze_congestion_formula as acf
except ImportError:
    import analyze_congestion_formula as acf


DEFAULT_DUMP_PATH = Path("seeandyougo_dump.sql")
DEFAULT_EVAL_EXTRA_DIR = Path("2026-04-data")
REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ENV_PATH = REPO_ROOT / ".env"


def load_dotenv_file(path: Path = DEFAULT_ENV_PATH) -> None:
    if not path.exists():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if value and ((value[0] == value[-1]) and value[0] in {"'", '"'}):
            value = value[1:-1]
        os.environ.setdefault(key, value)


load_dotenv_file()


@dataclass(frozen=True)
class DBConfig:
    host: str
    port: int
    user: str
    password: str
    database: str
    charset: str = "utf8mb4"

    @classmethod
    def from_env(cls) -> "DBConfig":
        return cls(
            host=os.environ["SEEANDYOUGO_DB_HOST"],
            port=int(os.environ.get("SEEANDYOUGO_DB_PORT", "3306")),
            user=os.environ["SEEANDYOUGO_DB_USER"],
            password=os.environ["SEEANDYOUGO_DB_PASSWORD"],
            database=os.environ.get("SEEANDYOUGO_DB_NAME", "seeandyougo"),
            charset=os.environ.get("SEEANDYOUGO_DB_CHARSET", "utf8mb4"),
        )


def has_db_env() -> bool:
    required = [
        "SEEANDYOUGO_DB_HOST",
        "SEEANDYOUGO_DB_USER",
        "SEEANDYOUGO_DB_PASSWORD",
    ]
    return all(os.environ.get(key) for key in required)


def build_engine(config: DBConfig | None = None):
    cfg = config or DBConfig.from_env()
    url = (
        f"mysql+pymysql://{quote_plus(cfg.user)}:{quote_plus(cfg.password)}@{cfg.host}:{cfg.port}/"
        f"{cfg.database}?charset={cfg.charset}"
    )
    return create_engine(
        url,
        future=True,
        pool_pre_ping=True,
        pool_recycle=1800,
        pool_size=10,
        max_overflow=10,
    )


def _coerce_connection_frame(raw: pd.DataFrame, source_table: str) -> pd.DataFrame:
    frame = raw.copy()
    if "connection_id" not in frame.columns:
        if "id" in frame.columns:
            frame = frame.rename(columns={"id": "connection_id"})
        else:
            frame["connection_id"] = range(1, len(frame) + 1)
    if "raw_time" not in frame.columns:
        if "time" in frame.columns:
            frame = frame.rename(columns={"time": "raw_time"})
        else:
            raise RuntimeError("Missing time/raw_time column in congestion query result.")
    required = ["connection_id", "connected", "restaurant", "raw_time"]
    missing = [col for col in required if col not in frame.columns]
    if missing:
        raise RuntimeError(f"Missing required congestion columns: {missing}")
    frame["source_table"] = source_table
    frame["timestamp"] = pd.to_datetime(frame["raw_time"], errors="coerce")
    frame["connected"] = pd.to_numeric(frame["connected"], errors="coerce")
    frame["restaurant"] = frame["restaurant"].astype("string")
    return frame[["source_table", "connection_id", "connected", "restaurant", "raw_time", "timestamp"]]


def load_congestion_from_db(
    engine=None,
    table_name: str = "connection",
) -> pd.DataFrame:
    db = engine or build_engine()
    query = text(
        f"""
        SELECT
          connection_id,
          connected,
          restaurant,
          time AS raw_time
        FROM `{table_name}`
        """
    )
    with db.begin() as conn:
        raw = pd.read_sql(query, conn)
    return _coerce_connection_frame(raw, table_name)


def load_holidays_from_db(engine=None) -> pd.DataFrame:
    db = engine or build_engine()
    with db.begin() as conn:
        raw = pd.read_sql(text("SELECT * FROM `holiday`"), conn)
    if raw.empty:
        return pd.DataFrame(columns=["date", "is_holiday"])
    date_col = "date" if "date" in raw.columns else raw.columns[0]
    flag_col = "is_holiday" if "is_holiday" in raw.columns else raw.columns[1]
    out = raw[[date_col, flag_col]].copy()
    out["date"] = pd.to_datetime(out[date_col]).dt.date
    flag = out[flag_col]
    if pd.api.types.is_bool_dtype(flag):
        out["is_holiday"] = flag.astype(bool)
    else:
        out["is_holiday"] = flag.astype(str).isin(["1", "True", "true", "\\x01", "b'\\x01'"])
    return out[["date", "is_holiday"]]


def load_optional_eval_csvs(eval_extra_dir: Path = DEFAULT_EVAL_EXTRA_DIR) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    if not eval_extra_dir.exists():
        return pd.DataFrame(columns=["source_table", "connection_id", "connected", "restaurant", "raw_time", "timestamp"])
    for path in sorted(eval_extra_dir.glob("*.csv")):
        raw = pd.read_csv(path)
        required = {"connection_id", "connected", "restaurant", "time"}
        if not required.issubset(raw.columns):
            missing = sorted(required - set(raw.columns))
            raise RuntimeError(f"{path} is missing required columns: {missing}")
        frame = raw[list(required)].copy().rename(columns={"time": "raw_time"})
        frame["source_table"] = acf.PRIMARY_TABLE
        frame["timestamp"] = pd.to_datetime(frame["raw_time"], errors="coerce")
        frame["connected"] = pd.to_numeric(frame["connected"], errors="coerce")
        frame["restaurant"] = frame["restaurant"].astype("string")
        frames.append(frame[["source_table", "connection_id", "connected", "restaurant", "raw_time", "timestamp"]])
    if not frames:
        return pd.DataFrame(columns=["source_table", "connection_id", "connected", "restaurant", "raw_time", "timestamp"])
    return pd.concat(frames, ignore_index=True)


def load_raw_and_holidays(
    source: str = "auto",
    dump_path: Path = DEFAULT_DUMP_PATH,
    eval_extra_dir: Path = DEFAULT_EVAL_EXTRA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    resolved = source
    if source == "auto":
        resolved = "db" if has_db_env() else "dump"

    if resolved == "db":
        engine = build_engine()
        raw = load_congestion_from_db(engine, table_name="connection")
        extra = load_optional_eval_csvs(eval_extra_dir)
        if not extra.empty:
            raw = pd.concat([raw, extra], ignore_index=True)
        holiday_df = load_holidays_from_db(engine)
        meta = {
            "source": "db",
            "database": os.environ.get("SEEANDYOUGO_DB_NAME", "seeandyougo"),
            "table": "connection",
            "eval_extra_dir": str(eval_extra_dir),
        }
        return raw, holiday_df, meta

    if resolved == "dump":
        sql_text = dump_path.read_text(encoding="utf-8")
        holiday_df = acf.load_holidays(sql_text)
        raw = acf.load_congestion(dump_path)
        extra = load_optional_eval_csvs(eval_extra_dir)
        if not extra.empty:
            raw = pd.concat([raw, extra], ignore_index=True)
            raw["timestamp"] = pd.to_datetime(raw["raw_time"], errors="coerce")
            raw["connected"] = pd.to_numeric(raw["connected"], errors="coerce")
            raw["restaurant"] = raw["restaurant"].astype("string")
        meta = {
            "source": "dump",
            "dump_path": str(dump_path),
            "eval_extra_dir": str(eval_extra_dir),
        }
        return raw, holiday_df, meta

    raise ValueError(f"Unsupported data source: {source}")


def load_modeling_dataset(
    source: str = "auto",
    dump_path: Path = DEFAULT_DUMP_PATH,
    eval_extra_dir: Path = DEFAULT_EVAL_EXTRA_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    raw, holiday_df, meta = load_raw_and_holidays(source, dump_path, eval_extra_dir)
    clean, _, _, _ = acf.clean_congestion(raw)
    modeling = clean[~clean["is_missing_suspect_day"]].copy()
    modeling = acf.add_academic_phase(modeling)
    meta = {
        **meta,
        "clean_rows": int(len(clean)),
        "modeling_rows": int(len(modeling)),
    }
    return modeling, holiday_df, meta
