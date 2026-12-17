"""CLI entrypoint for offline CICIDS-2017 / CIC-IoT-2023 preprocessing."""

from __future__ import annotations

import argparse
from pathlib import Path

from rmoe.config import PreprocessingConfig
from rmoe.data.labels import get_dataset_schema
from rmoe.data.preprocessing import prepare_dataset


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare raw NIDS CSV files into a balanced dataset.")
    parser.add_argument(
        "--dataset",
        choices=["cicids2017", "ciciot2023"],
        default="cicids2017",
        help="Target dataset schema adapter.",
    )
    parser.add_argument("--raw-dir", type=Path, required=True, help="Directory with raw CSV shards.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data/processed/final_data.csv"),
        help="Output CSV path.",
    )
    parser.add_argument(
        "--encoding",
        default=None,
        help="CSV encoding override (defaults to dataset schema: cp1252 for CICIDS-2017, utf-8 for CIC-IoT-2023).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed for resampling.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    schema = get_dataset_schema(args.dataset)
    config = PreprocessingConfig(
        dataset=args.dataset,
        raw_dir=args.raw_dir,
        output_path=args.output,
        encoding=args.encoding,
        random_state=args.seed,
        target_counts=schema.default_target_counts,
    )
    df = prepare_dataset(config)
    print(f"Saved {len(df)} rows across {df['Label'].nunique()} classes to {args.output}")
    print(df["Label"].value_counts().to_string())


if __name__ == "__main__":
    main()
