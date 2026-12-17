"""Helpers for stratified train/eval splitting across combined NIDS datasets."""

from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def split_unified_train_and_eval(
    combined: pd.DataFrame,
    eval_size: int = 6_000,
    seed: int = 42,
    max_train_rows: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Create a stratified, disjoint train/eval split across datasets and classes.

    Ensures ``eval_df`` represents both ``dataset_origin`` values (when present)
    and all 6 classes cleanly, and shuffles ``train_df`` deterministically.
    """
    if eval_size <= 0 or eval_size >= len(combined):
        raise ValueError(f"eval_size ({eval_size}) must be between 1 and {len(combined) - 1}.")

    if "dataset_origin" in combined.columns:
        strat_key = combined["dataset_origin"].astype(str) + "_" + combined["Label_encoded"].astype(str)
    else:
        strat_key = combined["Label_encoded"].astype(str)

    # Fall back cleanly if any rare stratum has < 2 samples
    vc = strat_key.value_counts()
    stratify = strat_key if int(vc.min()) >= 2 else combined["Label_encoded"]

    train_df, eval_df = train_test_split(
        combined,
        test_size=eval_size,
        random_state=seed,
        stratify=stratify,
    )

    train_df = train_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    eval_df = eval_df.reset_index(drop=True)

    if max_train_rows is not None and max_train_rows < len(train_df):
        train_df = train_df.iloc[:max_train_rows].reset_index(drop=True)

    return train_df, eval_df
