"""Offline preprocessing pipeline for CICIDS-2017 and CIC-IoT-2023 CSV datasets."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rmoe.config import PreprocessingConfig
from rmoe.data.labels import (
    CANONICAL_CICFLOWMETER_FEATURES,
    DatasetSchema,
    get_dataset_schema,
    normalize_raw_label,
)


def discover_csv_files(raw_dir: Path) -> list[Path]:
    """Recursively discover all CSV shards inside ``raw_dir`` in sorted order."""
    csv_files = sorted(Path(raw_dir).rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"No CSV files found in {raw_dir}. Place raw CSV shards under {raw_dir}."
        )
    return csv_files


def standardize_dataframe_columns(
    df: pd.DataFrame,
    schema: DatasetSchema,
) -> pd.DataFrame:
    """Strip headers, drop metadata/duplicate columns, and standardize feature names.

    When all 77 canonical CICFlowMeter features are present, columns are ordered
    identically to ``CANONICAL_CICFLOWMETER_FEATURES`` so CICIDS-2017 and
    CIC-IoT-2023 share an identical feature schema.
    """
    out = df.copy()
    out.columns = out.columns.str.strip()

    to_drop = [col for col in schema.drop_columns if col in out.columns and col != schema.label_column]
    if to_drop:
        out = out.drop(columns=to_drop)

    if schema.feature_rename_map:
        out = out.rename(columns=schema.feature_rename_map)

    if schema.label_column not in out.columns:
        raise KeyError(
            f"Expected label column '{schema.label_column}' not found in columns."
        )

    # Coerce feature columns to numeric in case raw shards contain string Inf/NaN tokens
    feature_cols = [col for col in out.columns if col != schema.label_column]
    for col in feature_cols:
        if not pd.api.types.is_numeric_dtype(out[col]):
            out[col] = pd.to_numeric(out[col], errors="coerce")

    if set(CANONICAL_CICFLOWMETER_FEATURES).issubset(feature_cols):
        ordered_cols = list(CANONICAL_CICFLOWMETER_FEATURES) + [schema.label_column]
        out = out[ordered_cols]

    return out


def load_raw_csvs(raw_dir: Path, encoding: str = "cp1252") -> pd.DataFrame:
    """Load and concatenate all CSV files under ``raw_dir``, stripping column whitespace.

    Args:
        raw_dir: Directory containing raw dataset CSV shards (top-level or nested).
        encoding: File encoding (``cp1252`` for CICIDS-2017, ``utf-8`` for CIC-IoT-2023).

    Returns:
        Combined DataFrame with stripped column names.
    """
    csv_files = discover_csv_files(raw_dir)
    frames: list[pd.DataFrame] = []
    for csv_path in csv_files:
        df = pd.read_csv(csv_path, encoding=encoding, low_memory=False)
        df.columns = df.columns.str.strip()
        frames.append(df)

    return pd.concat(frames, axis=0, ignore_index=True)


def sanitize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Replace +/-Inf with NaN and drop all incomplete rows."""
    cleaned = df.replace([np.inf, -np.inf], np.nan)
    return cleaned.dropna().reset_index(drop=True)


def consolidate_and_filter_labels(
    df: pd.DataFrame,
    schema: DatasetSchema,
) -> pd.DataFrame:
    """Consolidate attack subtypes into canonical classes and filter excluded labels.

    Args:
        df: Standardized, sanitized DataFrame containing ``schema.label_column``.
        schema: Dataset schema defining consolidation and exclusion rules.

    Returns:
        DataFrame with standardized ``Label`` column and integer ``Label_encoded``.
    """
    if schema.label_column not in df.columns:
        raise KeyError(
            f"Expected label column '{schema.label_column}' not found in columns."
        )

    out = df.copy()
    normalized = out[schema.label_column].map(normalize_raw_label)

    # Drop explicitly excluded rare/noisy classes
    keep_mask = ~normalized.isin(schema.unwanted_labels)
    out = out.loc[keep_mask].copy()
    normalized = normalized.loc[keep_mask]

    # Map raw labels to canonical macro class names, dropping unmapped unknowns
    mapped_labels = normalized.map(schema.consolidation_map)
    valid_mask = mapped_labels.notna()
    out = out.loc[valid_mask].copy()
    out["Label"] = mapped_labels.loc[valid_mask]

    if schema.label_column != "Label" and schema.label_column in out.columns:
        out = out.drop(columns=[schema.label_column])

    out["Label_encoded"] = out["Label"].map(schema.label_to_id).astype(int)
    return out.reset_index(drop=True)


def resample_balanced_dataset(
    df: pd.DataFrame,
    target_counts: dict[str, int],
    random_state: int = 42,
) -> pd.DataFrame:
    """Downsample each class up to ``target_counts[label]`` deterministically."""
    sampled_parts: list[pd.DataFrame] = []
    for label, count in target_counts.items():
        subset = df[df["Label"] == label]
        if subset.empty:
            continue
        n_take = min(len(subset), count)
        sampled_parts.append(subset.sample(n=n_take, random_state=random_state))

    if not sampled_parts:
        raise ValueError("No matching classes remained after resampling.")

    return pd.concat(sampled_parts, axis=0, ignore_index=True)


def prepare_dataset(config: PreprocessingConfig) -> pd.DataFrame:
    """Run the full shard-by-shard preprocessing pipeline and write the processed CSV."""
    schema = get_dataset_schema(config.dataset)
    encoding = config.encoding or schema.default_encoding
    csv_files = discover_csv_files(config.raw_dir)

    processed_shards: list[pd.DataFrame] = []
    for csv_path in csv_files:
        raw_shard = pd.read_csv(csv_path, encoding=encoding, low_memory=False)
        standardized = standardize_dataframe_columns(raw_shard, schema=schema)
        sanitized = sanitize_dataframe(standardized)
        consolidated = consolidate_and_filter_labels(sanitized, schema=schema)
        if not consolidated.empty:
            processed_shards.append(consolidated)

    if not processed_shards:
        raise ValueError(f"No valid rows remained after preprocessing files in {config.raw_dir}.")

    combined_df = pd.concat(processed_shards, axis=0, ignore_index=True)
    counts = config.target_counts if config.target_counts is not None else schema.default_target_counts
    final_df = resample_balanced_dataset(
        combined_df,
        target_counts=counts,
        random_state=config.random_state,
    )

    output_path = Path(config.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    final_df.to_csv(output_path, index=False)
    return final_df
