"""Canonical label taxonomies, feature standardization maps, and expert groups.

Follows Table 2 and Section 5.2.2 of the R-MoE paper directly:
- Group 0 (Stable / High-frequency & Volumetric): BENIGN (0), DoS (1), PortScan (2)
- Group 1 (Agile / Targeted & Distributed): DDoS (3), BruteForce (4), Bot (5)

Both CICIDS-2017 and CICFlowMeter-extracted CIC-IoT-2023 are standardized onto
the exact same 77 canonical CICFlowMeter flow features and 6 canonical classes.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

# Canonical Table 2 label taxonomy shared across CICIDS-2017, CIC-IoT-2023, and synthetic streams
CANONICAL_LABEL_TO_ID: dict[str, int] = {
    "BENIGN": 0,
    "DoS": 1,
    "PortScan": 2,
    "DDoS": 3,
    "BruteForce": 4,
    "Bot": 5,
}
CANONICAL_ID_TO_LABEL: dict[int, str] = {v: k for k, v in CANONICAL_LABEL_TO_ID.items()}

# Backward-compatible aliases
CICIDS2017_LABEL_TO_ID = CANONICAL_LABEL_TO_ID
CICIDS2017_ID_TO_LABEL = CANONICAL_ID_TO_LABEL
CICIOT2023_LABEL_TO_ID = CANONICAL_LABEL_TO_ID

GROUP_0_LABELS: frozenset[int] = frozenset({0, 1, 2})
GROUP_1_LABELS: frozenset[int] = frozenset({3, 4, 5})

# 77 canonical CICFlowMeter flow features (matching CICIDS-2017 without duplicate Fwd Header Length.1)
CANONICAL_CICFLOWMETER_FEATURES: tuple[str, ...] = (
    "Destination Port",
    "Flow Duration",
    "Total Fwd Packets",
    "Total Backward Packets",
    "Total Length of Fwd Packets",
    "Total Length of Bwd Packets",
    "Fwd Packet Length Max",
    "Fwd Packet Length Min",
    "Fwd Packet Length Mean",
    "Fwd Packet Length Std",
    "Bwd Packet Length Max",
    "Bwd Packet Length Min",
    "Bwd Packet Length Mean",
    "Bwd Packet Length Std",
    "Flow Bytes/s",
    "Flow Packets/s",
    "Flow IAT Mean",
    "Flow IAT Std",
    "Flow IAT Max",
    "Flow IAT Min",
    "Fwd IAT Total",
    "Fwd IAT Mean",
    "Fwd IAT Std",
    "Fwd IAT Max",
    "Fwd IAT Min",
    "Bwd IAT Total",
    "Bwd IAT Mean",
    "Bwd IAT Std",
    "Bwd IAT Max",
    "Bwd IAT Min",
    "Fwd PSH Flags",
    "Bwd PSH Flags",
    "Fwd URG Flags",
    "Bwd URG Flags",
    "Fwd Header Length",
    "Bwd Header Length",
    "Fwd Packets/s",
    "Bwd Packets/s",
    "Min Packet Length",
    "Max Packet Length",
    "Packet Length Mean",
    "Packet Length Std",
    "Packet Length Variance",
    "FIN Flag Count",
    "SYN Flag Count",
    "RST Flag Count",
    "PSH Flag Count",
    "ACK Flag Count",
    "URG Flag Count",
    "CWE Flag Count",
    "ECE Flag Count",
    "Down/Up Ratio",
    "Average Packet Size",
    "Avg Fwd Segment Size",
    "Avg Bwd Segment Size",
    "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk",
    "Fwd Avg Bulk Rate",
    "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate",
    "Subflow Fwd Packets",
    "Subflow Fwd Bytes",
    "Subflow Bwd Packets",
    "Subflow Bwd Bytes",
    "Init_Win_bytes_forward",
    "Init_Win_bytes_backward",
    "act_data_pkt_fwd",
    "min_seg_size_forward",
    "Active Mean",
    "Active Std",
    "Active Max",
    "Active Min",
    "Idle Mean",
    "Idle Std",
    "Idle Max",
    "Idle Min",
)

# Maps the 20 renamed CICFlowMeter columns in CIC-IoT-2023 onto canonical CICIDS-2017 names
CICIOT2023_TO_CANONICAL_FEATURES: dict[str, str] = {
    "Dst Port": "Destination Port",
    "Total Fwd Packet": "Total Fwd Packets",
    "Total Bwd packets": "Total Backward Packets",
    "Total Length of Fwd Packet": "Total Length of Fwd Packets",
    "Total Length of Bwd Packet": "Total Length of Bwd Packets",
    "CWR Flag Count": "CWE Flag Count",
    "Packet Length Min": "Min Packet Length",
    "Packet Length Max": "Max Packet Length",
    "Fwd Segment Size Avg": "Avg Fwd Segment Size",
    "Bwd Segment Size Avg": "Avg Bwd Segment Size",
    "Fwd Bytes/Bulk Avg": "Fwd Avg Bytes/Bulk",
    "Fwd Packet/Bulk Avg": "Fwd Avg Packets/Bulk",
    "Fwd Bulk Rate Avg": "Fwd Avg Bulk Rate",
    "Bwd Bytes/Bulk Avg": "Bwd Avg Bytes/Bulk",
    "Bwd Packet/Bulk Avg": "Bwd Avg Packets/Bulk",
    "Bwd Bulk Rate Avg": "Bwd Avg Bulk Rate",
    "FWD Init Win Bytes": "Init_Win_bytes_forward",
    "Bwd Init Win Bytes": "Init_Win_bytes_backward",
    "Fwd Act Data Pkts": "act_data_pkt_fwd",
    "Fwd Seg Size Min": "min_seg_size_forward",
}


@dataclass(frozen=True)
class DatasetSchema:
    """Dataset-specific feature standardization, label consolidation, and expert groups."""

    name: str
    label_column: str
    default_encoding: str
    consolidation_map: dict[str, str]
    unwanted_labels: frozenset[str]
    label_to_id: dict[str, int]
    group_0_ids: frozenset[int]
    group_1_ids: frozenset[int]
    default_target_counts: dict[str, int]
    feature_rename_map: dict[str, str] = field(default_factory=dict)
    drop_columns: frozenset[str] = field(default_factory=frozenset)


def normalize_raw_label(label: str) -> str:
    """Normalize cp1252 dash/encoding quirks in raw CSV class names.

    CICIDS-2017 CSVs contain replacement sequences (``Web Attack ï¿½ Brute Force``
    when UTF-8 U+FFFD is decoded as cp1252, en-dashes, or double spaces) that
    caused brittle string mismatches in the original notebooks.
    """
    cleaned = str(label).strip()
    cleaned = (
        cleaned.replace("\u00ef\u00bf\u00bd", "-")  # UTF-8 U+FFFD read as cp1252 ('ï¿½')
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\ufffd", "-")
        .replace("\x96", "-")
    )
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned.startswith("Web Attack"):
        cleaned = re.sub(r"^Web Attack\s*-?\s*", "Web Attack - ", cleaned)
    return cleaned


CICIDS2017_SCHEMA = DatasetSchema(
    name="cicids2017",
    label_column="Label",
    default_encoding="cp1252",
    consolidation_map={
        "BENIGN": "BENIGN",
        "DoS Hulk": "DoS",
        "DoS GoldenEye": "DoS",
        "DoS slowloris": "DoS",
        "DoS Slowhttptest": "DoS",
        "PortScan": "PortScan",
        "DDoS": "DDoS",
        "FTP-Patator": "BruteForce",
        "SSH-Patator": "BruteForce",
        "Web Attack - Brute Force": "BruteForce",
        "Bot": "Bot",
    },
    unwanted_labels=frozenset(
        {
            "Web Attack - XSS",
            "Web Attack - Sql Injection",
            "Heartbleed",
            "Infiltration",
        }
    ),
    label_to_id=CANONICAL_LABEL_TO_ID,
    group_0_ids=GROUP_0_LABELS,
    group_1_ids=GROUP_1_LABELS,
    default_target_counts={
        "BENIGN": 200_000,
        "DoS": 100_000,
        "PortScan": 60_000,
        "DDoS": 60_000,
        "BruteForce": 15_000,
        "Bot": 1_900,
    },
    feature_rename_map={},
    # Drop CICFlowMeter-2017's duplicate Fwd Header Length column for schema parity
    drop_columns=frozenset({"Fwd Header Length.1"}),
)


# CICFlowMeter-extracted CIC-IoT-2023 adapter (86 columns -> 77 canonical features + Category)
# Maps IoT categories onto the paper's 6-class taxonomy:
#   Group 0 (Stable): Benign -> BENIGN (0), DoS -> DoS (1), Reconnaissance -> PortScan (2)
#   Group 1 (Agile):  DDoS -> DDoS (3), Brute Force -> BruteForce (4), Mirai -> Bot (5)
CICIOT2023_SCHEMA = DatasetSchema(
    name="ciciot2023",
    label_column="Category",
    default_encoding="utf-8",
    consolidation_map={
        "Benign": "BENIGN",
        "DoS": "DoS",
        "Reconnaissance": "PortScan",
        "DDoS": "DDoS",
        "Brute Force": "BruteForce",
        "Mirai": "Bot",
    },
    unwanted_labels=frozenset(
        {
            "Web Attack",
            "Spoofing",
            "Malware",
        }
    ),
    label_to_id=CANONICAL_LABEL_TO_ID,
    group_0_ids=GROUP_0_LABELS,
    group_1_ids=GROUP_1_LABELS,
    default_target_counts={
        "BENIGN": 100_000,
        "DoS": 100_000,
        "PortScan": 60_000,
        "DDoS": 60_000,
        "BruteForce": 15_000,
        "Bot": 15_000,
    },
    feature_rename_map=CICIOT2023_TO_CANONICAL_FEATURES,
    # Drop session identifiers, timestamps, Protocol (absent in CICIDS-2017), and redundant label cols
    drop_columns=frozenset(
        {
            "Flow ID",
            "Src IP",
            "Src Port",
            "Dst IP",
            "Timestamp",
            "Protocol",
            "Label",
            "Attack Name",
        }
    ),
)

DATASET_SCHEMAS: dict[str, DatasetSchema] = {
    "cicids2017": CICIDS2017_SCHEMA,
    "ciciot2023": CICIOT2023_SCHEMA,
}


def get_dataset_schema(name: str) -> DatasetSchema:
    """Return the :class:`DatasetSchema` for a supported dataset name."""
    key = name.lower()
    if key not in DATASET_SCHEMAS:
        raise ValueError(f"Unsupported dataset '{name}'. Available: {sorted(DATASET_SCHEMAS)}")
    return DATASET_SCHEMAS[key]


def label_to_group(
    label_id: int,
    group_0_ids: frozenset[int] = GROUP_0_LABELS,
    group_1_ids: frozenset[int] | None = None,
) -> int:
    """Map an integer class ID to its expert group (0 = Stable, 1 = Agile)."""
    if label_id in group_0_ids:
        return 0
    expected_g1 = (
        GROUP_1_LABELS
        if (group_1_ids is None and group_0_ids == GROUP_0_LABELS)
        else group_1_ids
    )
    if expected_g1 is not None and label_id not in expected_g1:
        raise ValueError(
            f"Unknown label_id {label_id}: not in Group 0 {sorted(group_0_ids)} or Group 1 {sorted(expected_g1)}."
        )
    return 1
