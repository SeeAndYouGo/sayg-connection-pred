#!/usr/bin/env python3
"""Build an operational coefficient bundle from the live DB/dump without holdout evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

try:
    from . import analyze_congestion_formula as acf
    from . import build_final_a3_2025_weekday as base
    from . import build_final_a3_dow_baseline as dow
    from . import build_final_a3_dow_baseline_lean as lean
    from . import data_backend
    from . import run_simplified_formula_review as review
    from .compare_a3_weekday_window import apply_fixed_weekday_table
except ImportError:
    import analyze_congestion_formula as acf
    import build_final_a3_2025_weekday as base
    import build_final_a3_dow_baseline as dow
    import build_final_a3_dow_baseline_lean as lean
    import data_backend
    import run_simplified_formula_review as review
    from compare_a3_weekday_window import apply_fixed_weekday_table


DEFAULT_OUT_DIR = Path("analysis_outputs_simplified_review/operational_bundle")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="auto", choices=["auto", "db", "dump"])
    parser.add_argument("--dump", default=str(data_backend.DEFAULT_DUMP_PATH))
    parser.add_argument("--eval-extra-dir", default=str(data_backend.DEFAULT_EVAL_EXTRA_DIR))
    parser.add_argument(
        "--train-end",
        default=None,
        help="Exclusive training end timestamp. Defaults to the first day of the current month.",
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    return parser.parse_args()


def resolve_train_end(raw: str | None) -> pd.Timestamp:
    if raw:
        return pd.Timestamp(raw)
    now = pd.Timestamp.now(tz="Asia/Seoul").tz_localize(None)
    return pd.Timestamp(year=now.year, month=now.month, day=1)


def build_training_frames(
    modeling: pd.DataFrame,
    holiday_df: pd.DataFrame,
    train_end: pd.Timestamp,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, list[dict[str, object]]]:
    train_raw = modeling[modeling["timestamp"] < train_end].copy()
    if train_raw.empty:
        raise RuntimeError("Training split is empty.")

    periods = acf.build_initial_periods(train_raw)
    train = acf.add_period(train_raw, periods)
    tables = acf.feature_tables(train)
    fixed_table = base.build_train_window_weekday_table(train_raw)
    academic_table = tables["academic_factor"].copy()

    blocks: list[dict[str, object]] = []
    for horizon in review.HORIZONS:
        train_frame = acf.add_model_groups(
            acf.make_model_frame(train, tables, horizon, train, holiday_df)
        )
        train_frame = apply_fixed_weekday_table(train_frame, fixed_table)
        train_frame = dow.apply_dow_baseline(train_frame, fixed_table, train)
        blocks.append({"horizon": horizon, "train_frame": train_frame})
    return train_raw, fixed_table, academic_table, blocks


def fit_operational_coefficients(
    blocks: list[dict[str, object]],
) -> pd.DataFrame:
    candidate = lean.lean_candidate()
    rows: list[dict[str, object]] = []

    for block in blocks:
        horizon = int(block["horizon"])
        train_frame = block["train_frame"]
        assert isinstance(train_frame, pd.DataFrame)

        for model_group, train_group in train_frame.groupby("model_group"):
            result = base.fit_predict_group_targeted(train_group, train_group, horizon, candidate)
            if result is None:
                continue
            _, _, _, holiday_beta, phase_betas, coeff = result
            rows.append(
                {
                    "restaurant": str(train_group["restaurant"].iloc[0]),
                    "model_group": str(model_group),
                    "target_meal_period": str(train_group["target_meal_period"].iloc[0]),
                    "horizon_min": horizon,
                    "formula_variant": lean.FINAL_VARIANT,
                    "selection_role": "operational",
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

    if not rows:
        raise RuntimeError("No operational coefficients were produced.")
    return pd.DataFrame(rows).sort_values(["restaurant", "target_meal_period", "horizon_min"])


def main() -> None:
    args = parse_args()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_end = resolve_train_end(args.train_end)
    modeling, holiday_df, source_meta = data_backend.load_modeling_dataset(
        source=args.source,
        dump_path=Path(args.dump),
        eval_extra_dir=Path(args.eval_extra_dir),
    )
    train_raw, fixed_table, academic_table, blocks = build_training_frames(modeling, holiday_df, train_end)
    coefficients = fit_operational_coefficients(blocks)

    metadata = {
        "variant": lean.FINAL_VARIANT,
        "label": lean.FINAL_LABEL,
        "build_type": "operational_bundle",
        "data_source": source_meta,
        "clean_observation_range": {
            "start": str(modeling["timestamp"].min()),
            "end": str(modeling["timestamp"].max()),
            "rows": int(len(modeling)),
        },
        "training_data": {
            "start": str(train_raw["timestamp"].min()),
            "end_exclusive": str(train_end),
            "rows": int(len(train_raw)),
        },
        "weekday_table_rows": int(len(fixed_table)),
        "academic_table_rows": int(len(academic_table)),
        "coefficient_rows": int(len(coefficients)),
        "supported_horizons": list(review.HORIZONS),
    }

    coefficients.to_csv(out_dir / "coefficients.csv", index=False)
    fixed_table.to_csv(out_dir / "weekday_table_train_window.csv", index=False)
    academic_table.to_csv(out_dir / "academic_factor.csv", index=False)
    (out_dir / "metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (out_dir / "README.md").write_text(
        "\n".join(
            [
                "# Operational A3 Bundle",
                "",
                f"- variant: `{lean.FINAL_VARIANT}`",
                f"- train end exclusive: `{train_end}`",
                f"- coefficient rows: `{len(coefficients)}`",
                f"- weekday table rows: `{len(fixed_table)}`",
                f"- academic table rows: `{len(academic_table)}`",
                f"- data source: `{source_meta['source']}`",
                "",
                "이 번들은 운영용 계수/요일표만 저장한다. holdout 평가 결과는 포함하지 않는다.",
            ]
        ),
        encoding="utf-8",
    )

    print(f"Wrote {out_dir / 'coefficients.csv'}")
    print(f"Wrote {out_dir / 'weekday_table_train_window.csv'}")
    print(f"Wrote {out_dir / 'academic_factor.csv'}")
    print(f"Wrote {out_dir / 'metadata.json'}")


if __name__ == "__main__":
    main()
