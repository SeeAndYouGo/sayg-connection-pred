#!/usr/bin/env python3
"""Rebuild prediction_* tables and switch the active model version."""

from __future__ import annotations

import argparse
import json

import pandas as pd

import data_backend
import prediction_store


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="db", choices=["db", "dump", "auto"])
    parser.add_argument("--train-end", default=None)
    parser.add_argument("--model-key", default=prediction_store.MODEL_KEY)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    engine = data_backend.build_engine()
    train_end = pd.Timestamp(args.train_end) if args.train_end else None
    assets = prediction_store.persist_new_active_model(
        engine,
        source=args.source,
        model_key=args.model_key,
        train_end=train_end,
    )
    print(json.dumps(assets["metadata"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
