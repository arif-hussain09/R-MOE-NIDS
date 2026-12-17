"""Unit tests for raw CSV ingestion, feature standardization, label consolidation, and resampling."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from rmoe.config import PreprocessingConfig
from rmoe.data.labels import (
    CANONICAL_CICFLOWMETER_FEATURES,
    CICIDS2017_SCHEMA,
    CICIOT2023_SCHEMA,
    CICIOT2023_TO_CANONICAL_FEATURES,
)
from rmoe.data.preprocessing import (
    consolidate_and_filter_labels,
    load_raw_csvs,
    prepare_dataset,
    resample_balanced_dataset,
    sanitize_dataframe,
    standardize_dataframe_columns,
)
from rmoe.data.stream import (
    load_processed_csv_stream,
    prepare_dataframe_stream_and_holdouts,
)


def test_load_raw_csvs_strips_column_whitespace_and_recurses(tmp_path: Path) -> None:
    nested = tmp_path / "nested_group"
    nested.mkdir()
    shard_1 = tmp_path / "part1.csv"
    shard_2 = nested / "part2.csv"
    shard_1.write_text(" Flow Duration , Fwd Packets , Label \n10,2,BENIGN\n", encoding="cp1252")
    shard_2.write_text(" Flow Duration , Fwd Packets , Label \n20,4,DDoS\n", encoding="cp1252")

    df = load_raw_csvs(tmp_path, encoding="cp1252")
    assert list(df.columns) == ["Flow Duration", "Fwd Packets", "Label"]
    assert len(df) == 2


def test_sanitize_dataframe_drops_inf_and_nan() -> None:
    raw = pd.DataFrame(
        {
            "f1": [1.0, np.inf, -np.inf, np.nan, 5.0],
            "f2": [2.0, 3.0, 4.0, 5.0, 6.0],
            "Label": ["BENIGN"] * 5,
        }
    )
    cleaned = sanitize_dataframe(raw)
    assert len(cleaned) == 2
    assert cleaned["f1"].tolist() == [1.0, 5.0]


def test_consolidate_and_filter_cicids2017_labels_including_cp1252_mangled_dash() -> None:
    raw = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
            "Label": [
                "BENIGN",
                "DoS Hulk",
                "DoS GoldenEye",
                "Web Attack \u2013 Brute Force",
                "Web Attack \u00ef\u00bf\u00bd Brute Force",
                "Web Attack \u00ef\u00bf\u00bd XSS",
                "Heartbleed",
                "Bot",
            ],
        }
    )
    out = consolidate_and_filter_labels(raw, schema=CICIDS2017_SCHEMA)
    assert out["Label"].tolist() == ["BENIGN", "DoS", "DoS", "BruteForce", "BruteForce", "Bot"]
    assert out["Label_encoded"].tolist() == [0, 1, 1, 4, 4, 5]


def test_consolidate_and_filter_ciciot2023_categories() -> None:
    raw = pd.DataFrame(
        {
            "Rate": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
            "Category": [
                "Benign",
                "DoS",
                "Reconnaissance",
                "DDoS",
                "Brute Force",
                "Mirai",
                "Spoofing",
            ],
        }
    )
    out = consolidate_and_filter_labels(raw, schema=CICIOT2023_SCHEMA)
    assert out["Label"].tolist() == ["BENIGN", "DoS", "PortScan", "DDoS", "BruteForce", "Bot"]
    assert out["Label_encoded"].tolist() == [0, 1, 2, 3, 4, 5]


def test_standardize_features_unifies_cicids2017_and_ciciot2023_to_77_canonical_columns() -> None:
    # Build synthetic CICIDS-2017 header with duplicate Fwd Header Length.1
    row_2017 = {col: 1.0 for col in CANONICAL_CICFLOWMETER_FEATURES}
    row_2017["Fwd Header Length.1"] = 1.0
    row_2017["Label"] = "BENIGN"
    df_2017 = standardize_dataframe_columns(pd.DataFrame([row_2017]), schema=CICIDS2017_SCHEMA)

    # Build synthetic CIC-IoT-2023 header with metadata cols + 20 renamed features + 3 label cols
    inv_rename = {v: k for k, v in CICIOT2023_TO_CANONICAL_FEATURES.items()}
    row_2023 = {inv_rename.get(col, col): 1.0 for col in CANONICAL_CICFLOWMETER_FEATURES}
    row_2023.update(
        {
            "Flow ID": "1.1.1.1-2.2.2.2",
            "Src IP": "1.1.1.1",
            "Src Port": 12345,
            "Dst IP": "2.2.2.2",
            "Timestamp": "2023-01-01 00:00:00",
            "Protocol": 6,
            "Label": "Normal",
            "Category": "Benign",
            "Attack Name": "Benign",
        }
    )
    df_2023 = standardize_dataframe_columns(pd.DataFrame([row_2023]), schema=CICIOT2023_SCHEMA)

    feats_2017 = [c for c in df_2017.columns if c != "Label"]
    feats_2023 = [c for c in df_2023.columns if c != "Category"]
    assert feats_2017 == list(CANONICAL_CICFLOWMETER_FEATURES)
    assert feats_2023 == list(CANONICAL_CICFLOWMETER_FEATURES)
    assert len(feats_2017) == 77


def test_resample_and_prepare_dataset_end_to_end(tmp_path: Path) -> None:
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()
    rows = []
    for _ in range(10):
        rows.append("1.0,2.0,BENIGN")
    for _ in range(8):
        rows.append("3.0,4.0,DDoS")
    rows.append("inf,1.0,BENIGN")
    rows.append("1.0,1.0,Infiltration")

    (raw_dir / "sample.csv").write_text(
        " f1 , f2 , Label \n" + "\n".join(rows) + "\n",
        encoding="cp1252",
    )

    out_csv = tmp_path / "processed" / "final.csv"
    cfg = PreprocessingConfig(
        dataset="cicids2017",
        raw_dir=raw_dir,
        output_path=out_csv,
        target_counts={"BENIGN": 4, "DDoS": 3},
        random_state=42,
    )
    df = prepare_dataset(cfg)
    assert out_csv.exists()
    assert df["Label"].value_counts().to_dict() == {"BENIGN": 4, "DDoS": 3}

    df_repeat = resample_balanced_dataset(df, {"BENIGN": 2, "DDoS": 2}, random_state=42)
    assert len(df_repeat) == 4


def test_prepare_dataset_ciciot2023_nested_shards_and_stream_holdouts(tmp_path: Path) -> None:
    raw_dir = tmp_path / "iot_raw"
    benign_dir = raw_dir / "Benign"
    dos_dir = raw_dir / "DoS"
    mirai_dir = raw_dir / "Mirai"
    spoof_dir = raw_dir / "Spoofing"
    for d in (benign_dir, dos_dir, mirai_dir, spoof_dir):
        d.mkdir(parents=True)

    header = "Flow ID,Src IP,Dst Port,Flow Duration,Label,Category,Attack Name\n"
    (benign_dir / "Benign.csv").write_text(
        header + "id1,10.0.0.1,80,100.0,Normal,Benign,Benign\n" * 6,
        encoding="utf-8",
    )
    (dos_dir / "SYN_Flood.csv").write_text(
        header + "id2,10.0.0.2,80,200.0,Attack,DoS,SYN Flood\n" * 6,
        encoding="utf-8",
    )
    (mirai_dir / "Greeth_Flood.csv").write_text(
        header + "id3,10.0.0.3,80,300.0,Attack,Mirai,Greeth Flood\n" * 6,
        encoding="utf-8",
    )
    (spoof_dir / "DNS_Spoofing.csv").write_text(
        header + "id4,10.0.0.4,53,400.0,Attack,Spoofing,DNS Spoofing\n" * 2,
        encoding="utf-8",
    )

    out_csv = tmp_path / "iot_processed.csv"
    cfg = PreprocessingConfig(
        dataset="ciciot2023",
        raw_dir=raw_dir,
        output_path=out_csv,
        random_state=42,
    )
    df = prepare_dataset(cfg)
    assert set(df["Label"]) == {"BENIGN", "DoS", "Bot"}
    assert "Flow ID" not in df.columns and "Src IP" not in df.columns
    assert "Destination Port" in df.columns
    assert len(df) == 18

    train_stream, h0, h1 = load_processed_csv_stream(
        out_csv,
        dataset_name="ciciot2023",
        holdout_per_group=2,
        seed=42,
    )
    train_items = list(train_stream)
    assert len(h0) == 2 and all(y in CICIOT2023_SCHEMA.group_0_ids for _, y in h0)
    assert len(h1) == 2 and all(y in CICIOT2023_SCHEMA.group_1_ids for _, y in h1)
    assert len(train_items) == 14

    t0, empty_g0, empty_g1 = prepare_dataframe_stream_and_holdouts(
        df=df, schema=CICIOT2023_SCHEMA, holdout_per_group=0, seed=42
    )
    assert empty_g0 == [] and empty_g1 == []
    assert len(list(t0)) == 18
