# CS224W Datacenter Placement

## Overview
We are creating a graph such that US counties as the basic node in the graph and enrich each node with environmental, socioeconomic, and infrastructure signals sourced from recent public datasets. The graph is consumed by a Graph Neural Network (GNN) that learns how neighboring counties influence one another when selecting new datacenter locations. The updated pipeline fuses NOAA weather summaries, Census population estimates, housing and distance-to-metro metrics, electricity prices, available water (nice-to-have), and eGRID infrastructure indicators (powerplants, datacenters) before training a two-layer GCN that predicts regional suitability scores.

## Feature Set

The final county-level dataset (`data/processed/unaugmented_county_dataset.csv`) includes **28 features** across:
- **Geography & Climate:** Location, land area, population density, temperature, altitude
- **Economics:** Income, unemployment, housing costs, poverty rate
- **Energy Infrastructure:** Powerplant capacity, CO₂ intensity, renewable share, electricity costs
- **Connectivity:** Fiber coverage (FCC) and Ookla performance metrics (download/upload speeds, latency)
- **Risk Assessment:** NRI risk, expected annual loss, and resilience scores
- **Target Label:** Binary indicator (1 if county has datacenters, 0 otherwise)

**Edge Features:** Counties connect to all bordering counties, with a `same_state` binary flag on each edge.

## Data Preprocessing

The preprocessing pipeline consists of three steps:
1. **Download** raw datasets from Google Drive (`data/raw/download_datasets.py`)
2. **Clean** individual datasets using 7 specialized scripts in `data/raw/clean_scripts/`
3. **Merge** all cleaned datasets with domain-knowledge-based imputation (`data/processed/merge_clean_script.py`)

**For detailed preprocessing documentation, see [`data/README.md`](data/README.md).**

Quick start:
```bash
# Download, clean, and merge all datasets
python data/raw/download_datasets.py
python data/raw/clean_scripts/counties_master_clean.py
python data/raw/clean_scripts/counties_eia.py
python data/raw/clean_scripts/powerplant_clean.py
python data/raw/clean_scripts/datacenters_clean.py
python data/raw/clean_scripts/ffc_broadband_clean.py
python data/raw/clean_scripts/ookla_clean.py
python data/raw/clean_scripts/nri_hazard_clean.py
python data/processed/merge_clean_script.py
```

## Graph Construction
- **Nodes:** Each county row in `data/processed/unaugmented_county_dataset.csv` becomes one node, with all features as node attributes.
- **Edges:** Counties that share a border (derived from the TIGER geometry) are connected, ensuring geographic continuity and allowing information to diffuse along state lines.
- **Edge Metadata:** Every edge stores a `same_state` indicator (1 if both counties share the same state abbreviation, else 0). These features can be passed to PyG layers that accept edge attributes or used for filtering/weighting.
- **Targets:** By default we train on the `label` column (binary: 1 if county has datacenters, 0 otherwise). See `src/train.py --target-column` to use a different target.

## Model Architecture
`src/models.py` now houses a concise `DataCenterGCN`:
- Two stacked `GCNConv` layers (hidden size configurable via `--hidden`) with ReLU + dropout after each pass capture both local and second-order neighborhood effects.
- A linear prediction head outputs a single logit per county, enabling binary classification or ranking after applying a sigmoid.
- Xavier initialization plus explicit `reset_parameters` keep training stable as we iterate on the expanding feature set.
This setup is a strong baseline that can later be extended with edge-aware convolutions once we begin consuming the `same_state` flag or other relational features.

## Repository Layout
- `data/`: Convenience scripts and storage for fetched datasets (`raw/` for downloads, `processed/` for cleaned artifacts). Large files should be ignored via `.gitignore`.
- `notebooks/`: Colab-friendly notebooks for exploration, graph construction, and model training.
- `src/`: Core Python package containing dataset loaders, the GCN model, utilities, and the training loop.
- `report/`: Project writeups, figures, and the proposal draft.
- `run.sh`: Shortcut script that forwards arguments to the training entry point.

## Getting Started
1. Install [uv](https://github.com/astral-sh/uv) if you haven't already: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Sync dependencies: `uv sync --python 3.11` (this creates a virtual environment at `.venv` and installs all dependencies)
3. Activate the environment: `source .venv/bin/activate` (or use `uv run` to run commands in the environment)
4. Run the preprocessing pipeline (see [`data/README.md`](data/README.md)) to generate `data/processed/unaugmented_county_dataset.csv`
5. Generate or update the sparse adjacency / edge-feature matrices that encode bordering counties and the `same_state` bit (store them under `data/processed/`)

## Running Experiments
```
./run.sh --features data/processed/unaugmented_county_dataset.csv \
         --adjacency data/processed/county_adjacency.npz \
         --target-column label \
         --device cpu
```
Arguments are forwarded to `python -m src.train`; run `./run.sh --help` to see all options, including hidden size, dropout, and checkpoint directory.

## Notes
- Checkpoints are stored in `checkpoints/` by default; override with `--checkpoint-dir`.
- For detailed data preprocessing documentation, see [`data/README.md`](data/README.md).
- Update the notebooks as you iterate on feature engineering, especially when adding new data sources.
- Replace `report/proposal.pdf` with your actual proposal and future milestone reports, and document any new data assumptions there for reproducibility.
