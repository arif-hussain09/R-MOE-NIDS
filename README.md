# Resilient Mixture-of-Experts (R-MoE) — Live NIDS, Monitoring & Dev Agents

Modular, unit-tested Python implementation of the **Resilient Mixture-of-Experts (R-MoE)** architecture for non-stationary Network Intrusion Detection Systems (NIDS), extended with a persistent live monitoring runtime, FastAPI + React dashboard, manual model health checks, 3-way drift detection, and independent development-time Bug Finder / Bug Fixer agents.

## Project Structure

```text
R-MoE-Architecture-Comparisions/
├── configs/                 # Experiment, runtime, alert severity, and sweep YAML configs
├── data/
│   ├── raw/cicids2017/      # Raw CICIDS-2017 CSV shards
│   ├── raw/ciciot2023/      # Raw CIC-IoT-2023 CSV shards
│   ├── processed/           # Standardized 77-feature CSVs (cicids2017.csv, ciciot2023.csv)
│   └── eval/                # Frozen ground-truth evaluation holdouts (for Manual Health Checks)
├── artifacts/
│   ├── models/<version>/    # Serialized model.pkl, manifest.json, reference_stats.json
│   ├── runtime/             # Persistent SQLite WAL database (ids_monitoring.db)
│   └── backups/             # Online SQLite backups
├── frontend/                # React + TypeScript + Vite monitoring dashboard
├── dev_agents/              # Independent dev-time Bug Finder & Bug Fixer agents + reports/
├── notebooks/               # Original Colab research notebooks (archived reference)
├── outputs/                 # Offline benchmark summaries & plots
├── scripts/                 # CLIs: prepare_data.py, train_export.py, run_experiment.py, run_sweep.py, run_ids_server.py
├── src/rmoe/
│   ├── config.py            # Typed dataclasses & YAML loader
│   ├── data/                # Canonical 77-feature schemas, preprocessing, stream splits
│   ├── drift/               # Offline sudden drift injector
│   ├── models/              # Baselines, ResilientMoE, and SHA-256 model registry
│   ├── evaluation/          # Prequential runner, calibration (ECE/Brier), latency, sweeps
│   ├── storage/             # SQLite WAL repository & non-blocking AsyncBatchWriter
│   ├── runtime/             # Flow ingestion/validation, inference worker, alerts, health check, 3-way drift
│   └── api/                 # FastAPI REST + WebSocket server
├── tests/                   # Comprehensive pytest unit & integration suite
├── .python-version          # Pins Python 3.12 for uv
├── pyproject.toml
├── requirements.txt
└── uv.lock
```

## Setup (`uv` + Node.js)

Inside `R-MoE-Architecture-Comparisions/`:

```powershell
uv sync
cd frontend && npm.cmd install && npm.cmd run build && cd ..
```

## Running Tests

```powershell
uv run pytest tests/ -v
```

## Training & Live IDS Quickstart

1. **Train & Export the Unified Model (`v1.0.0-unified`)**:
   ```powershell
   uv run python scripts/train_export.py --version v1.0.0-unified --eval-size 6000
   ```
2. **Start the Live IDS Backend + Dashboard**:
   ```powershell
   uv run python scripts/run_ids_server.py --config configs/runtime.yaml
   ```
   Then open `http://127.0.0.1:8000` (built dashboard) or run `npm.cmd run dev` in `frontend/` for Vite hot-reload on `http://localhost:5173`.
3. **Development-Time Bug Finder & Fixer (Independent of IDS Runtime)**:
   ```powershell
   uv run python -m dev_agents.bug_finder --run-tests
   ```
