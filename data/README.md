# Datasets Directory

Place your raw Kaggle CSV files in the matching `data/raw/` subfolder before running preprocessing.

## Folder Layout

```text
data/
├── raw/
│   ├── cicids2017/    <- Place CICIDS-2017 MachineLearningCVE/*.csv shards here
│   └── ciciot2023/    <- Place CIC-IoT-2023 *.csv files here
└── processed/         <- Balanced output CSVs written by scripts/prepare_data.py
```

## Preprocessing Commands

From `R-MoE-Architecture-Comparisions/`:

```powershell
# 1. CICIDS-2017
uv run python scripts/prepare_data.py --dataset cicids2017 --raw-dir data/raw/cicids2017 --output data/processed/cicids2017.csv

# 2. CIC-IoT-2023
uv run python scripts/prepare_data.py --dataset ciciot2023 --raw-dir data/raw/ciciot2023 --output data/processed/ciciot2023.csv
```
