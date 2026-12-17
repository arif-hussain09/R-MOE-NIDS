"""Streaming dataset wrappers, holdout splitters, and synthetic NIDS generator."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pandas as pd
from river import stream

from rmoe.data.labels import (
    CICIDS2017_LABEL_TO_ID,
    GROUP_0_LABELS,
    GROUP_1_LABELS,
    DatasetSchema,
    get_dataset_schema,
)

StreamSample = tuple[dict[str, float], int]


def prepare_dataframe_stream_and_holdouts(
    df: pd.DataFrame,
    schema: DatasetSchema,
    holdout_per_group: int = 500,
    seed: int = 42,
) -> tuple[Iterator[StreamSample], list[StreamSample], list[StreamSample]]:
    """Shuffle a prepared DataFrame and split static Group 0 / Group 1 holdouts.

    Args:
        df: Prepared DataFrame with numeric feature columns and ``Label`` or
            ``Label_encoded``.
        schema: Dataset schema specifying canonical class IDs and group partitions.
        holdout_per_group: Number of samples to hold out per expert group for
            catastrophic forgetting evaluation.
        seed: Random seed controlling shuffling and holdout sampling.

    Returns:
        Tuple of ``(train_stream, holdout_group_0, holdout_group_1)``.
    """
    work_df = df.copy()
    if "Label_encoded" not in work_df.columns:
        if "Label" in work_df.columns:
            work_df["Label_encoded"] = work_df["Label"].map(schema.label_to_id)
        elif schema.label_column in work_df.columns:
            work_df["Label_encoded"] = work_df[schema.label_column].map(schema.label_to_id)
        else:
            raise KeyError("DataFrame must include 'Label_encoded', 'Label', or schema label column.")

    work_df = work_df.dropna(subset=["Label_encoded"]).copy()
    work_df["Label_encoded"] = work_df["Label_encoded"].astype(int)
    work_df = work_df.sample(frac=1.0, random_state=seed).reset_index(drop=True)

    df_g0 = work_df[work_df["Label_encoded"].isin(schema.group_0_ids)]
    df_g1 = work_df[work_df["Label_encoded"].isin(schema.group_1_ids)]

    n_g0 = min(holdout_per_group, len(df_g0))
    n_g1 = min(holdout_per_group, len(df_g1))

    sample_g0 = df_g0.sample(n=n_g0, random_state=seed) if n_g0 > 0 else df_g0.iloc[0:0]
    sample_g1 = df_g1.sample(n=n_g1, random_state=seed) if n_g1 > 0 else df_g1.iloc[0:0]

    remaining = work_df.drop(sample_g0.index).drop(sample_g1.index)

    drop_cols = [c for c in ("Label", "Label_encoded", "Group", schema.label_column) if c in work_df.columns]

    holdout_g0 = (
        list(stream.iter_pandas(sample_g0.drop(columns=drop_cols), sample_g0["Label_encoded"]))
        if len(sample_g0) > 0
        else []
    )
    holdout_g1 = (
        list(stream.iter_pandas(sample_g1.drop(columns=drop_cols), sample_g1["Label_encoded"]))
        if len(sample_g1) > 0
        else []
    )
    train_stream = (
        stream.iter_pandas(remaining.drop(columns=drop_cols), remaining["Label_encoded"])
        if len(remaining) > 0
        else iter(())
    )
    return train_stream, holdout_g0, holdout_g1


def load_processed_csv_stream(
    csv_path: Path,
    dataset_name: str = "cicids2017",
    holdout_per_group: int = 500,
    seed: int = 42,
) -> tuple[Iterator[StreamSample], list[StreamSample], list[StreamSample]]:
    """Load a preprocessed CSV from disk and return train stream + holdout lists."""
    schema = get_dataset_schema(dataset_name)
    df = pd.read_csv(csv_path)
    return prepare_dataframe_stream_and_holdouts(
        df=df,
        schema=schema,
        holdout_per_group=holdout_per_group,
        seed=seed,
    )


def generate_synthetic_nids_dataframe(
    n_samples: int = 5_000,
    n_features: int = 20,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic 6-class tabular stream mirroring CICIDS-2017 structure.

    Group 0 classes (0, 1, 2) and Group 1 classes (3, 4, 5) inhabit separable
    Gaussian clusters so online Hoeffding trees can learn meaningful decision
    boundaries in seconds during offline testing and CI.
    """
    if n_features < 6:
        raise ValueError("n_features must be at least 6 to represent 6 distinct class signals.")

    rng = np.random.default_rng(seed)
    # Approximate proportions inspired by Table 2, ensuring all 6 classes appear
    probs = np.array([0.40, 0.22, 0.14, 0.14, 0.06, 0.04])
    labels = rng.choice(np.arange(6), size=n_samples, p=probs)

    X = rng.normal(loc=0.0, scale=0.6, size=(n_samples, n_features))
    for class_id in range(6):
        mask = labels == class_id
        # Give Group 0 vs Group 1 distinct macro sign on feature 0, plus class-specific spike
        group_offset = -2.5 if class_id in GROUP_0_LABELS else 2.5
        X[mask, 0] += group_offset
        X[mask, class_id % n_features] += 3.0
        X[mask, (class_id + 1) % n_features] += 1.5

    columns = [f"f_{idx}" for idx in range(n_features)]
    df = pd.DataFrame(X, columns=columns)
    id_to_label = {v: k for k, v in CICIDS2017_LABEL_TO_ID.items()}
    df["Label_encoded"] = labels
    df["Label"] = df["Label_encoded"].map(id_to_label)
    return df
