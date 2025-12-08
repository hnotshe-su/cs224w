# CS224W Datacenter Placement

## Overview
We are creating a graph such that US counties as the basic node in the graph and enrich each node with environmental, socioeconomic, and infrastructure signals sourced from recent public datasets. The graph is consumed by a Graph Neural Network (GNN) that learns how neighboring counties influence one another when selecting new datacenter locations. The updated pipeline fuses NOAA weather summaries, Census population estimates, housing and distance-to-metro metrics, electricity prices, available water (nice-to-have), and eGRID infrastructure indicators (powerplants, datacenters) before training a two-layer GCN that predicts regional suitability scores.

## Feature Set

The final county-level dataset (`data/processed/unaugmented_county_dataset_normalized.csv`) includes **26 features** (after normalization and excluding ID columns) across:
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

The graph construction process is documented in `notebooks/graph_construction.ipynb`. The workflow:

1. **Load Features:** Read normalized county features from `data/processed/unaugmented_county_dataset_normalized.csv`
2. **Build Adjacency:** Construct undirected adjacency matrix from `data/raw/county_adjacency_raw.txt` using FIPS code alignment
3. **Create PyG Graph:** Combine features and adjacency into a PyTorch Geometric `Data` object
4. **Save Graph:** Store the graph as `data/processed/county_graph.pt` for reuse

**Graph Structure:**
- **Nodes:** Each county (3,142 total) with 26 normalized features per node
- **Edges:** Counties that share a border are connected (9,235 undirected edges, 18,470 total)
- **Edge Weights:** Currently unweighted (all edges have weight 1.0), but can be weighted by border length
- **Targets:** Binary classification label (1 if county has datacenters, 0 otherwise) stored in `data.y`

The adjacency matrix is also saved separately as `data/processed/adjacency.npz` for direct loading.

## Model Architecture

`src/models.py` contains the `CountyGCN` model:
- **Input Layer:** Linear projection from input features (26) to hidden dimension (default 64)
- **GCN Layers:** 4 stacked `GCNConv` layers with residual connections and batch normalization
- **Regularization:** Dropout (default 0.3) after each layer for regularization
- **Output:** MLP head (hidden → 32 → 2) for binary classification
- **Loss:** Weighted CrossEntropyLoss for binary classification (handles class imbalance)

The model uses improved GCN convolutions with residual connections to capture both local and higher-order neighborhood effects. Training uses node-level train/validation splits on the single county graph.

### Class Imbalance Handling

The dataset is highly imbalanced: ~96% of counties have no mega datacenter, only ~4% have them. To address this:
- **Class weights** are computed as `n_samples / (n_classes × n_samples_per_class)`, giving the minority class (datacenters) ~26× higher weight
- **F1 score** is used for early stopping instead of accuracy (which can be misleading for imbalanced data)
- The `GCNTrainer` class accepts an optional `class_weights` parameter

## Repository Layout
- `data/`: Convenience scripts and storage for fetched datasets (`raw/` for downloads, `processed/` for cleaned artifacts). Large files should be ignored via `.gitignore`.
- `notebooks/`: Jupyter notebooks for graph construction (`graph_construction.ipynb`) and model training (`gcn_training.ipynb`).
- `src/`: Core Python package containing:
  - `datasets.py`: Dataset loaders and graph construction utilities
  - `models.py`: CountyGCN model definition
  - `train.py`: Training loop and utilities
  - `utils.py`: Helper functions
- `report/`: Project writeups, figures, and the proposal draft.
- `run.sh`: Shortcut script that forwards arguments to the training entry point.
- `checkpoints/`: Directory where model checkpoints are saved during training.

## Getting Started
1. Install [uv](https://github.com/astral-sh/uv) if you haven't already: `curl -LsSf https://astral.sh/uv/install.sh | sh`
2. Sync dependencies: `uv sync --python 3.11` (this creates a virtual environment at `.venv` and installs all dependencies)
3. Activate the environment: `source .venv/bin/activate` (or use `uv run` to run commands in the environment)
4. Run the preprocessing pipeline (see [`data/README.md`](data/README.md)) to generate `data/processed/unaugmented_county_dataset_normalized.csv`
5. Build the graph: Run `notebooks/graph_construction.ipynb` to create `data/processed/county_graph.pt` and `data/processed/adjacency.npz`

## Running Experiments

**Option 1: Train using saved graph (recommended)**
```bash
./run.sh --graph data/processed/county_graph.pt --device cpu
```

**Option 2: Train by loading features and adjacency separately**
```bash
./run.sh --features data/processed/unaugmented_county_dataset_normalized.csv \
         --adjacency data/processed/adjacency.npz \
         --target-column label \
         --device cpu
```

**Training Options:**
- `--graph`: Path to saved graph file (.pt) - fastest option
- `--features`: Path to feature CSV (required if not using --graph)
- `--adjacency`: Path to adjacency matrix (.npz) (required if not using --graph)
- `--target-column`: Target column name (default: `label`)
- `--device`: Device to use (`cpu` or `cuda`)
- `--hidden`: Hidden dimension size (default: 64)
- `--dropout`: Dropout probability (default: 0.2)
- `--lr`: Learning rate (default: 0.001)
- `--max-epochs`: Maximum training epochs (default: 200)
- `--patience`: Early stopping patience (default: 10)
- `--val-split`: Validation split ratio (default: 0.2)
- `--checkpoint-dir`: Directory for checkpoints (default: `checkpoints/`)

Run `./run.sh --help` or `uv run python -m src.train --help` to see all options.

**Option 3: Interactive training with baseline comparison**

Run `notebooks/gcn_training.ipynb` for an interactive workflow that:
- Trains a Logistic Regression baseline (no graph structure)
- Trains CountyGCN with class-weighted loss
- Compares metrics and visualizes results

## Notes
- Checkpoints are stored in `checkpoints/` by default; override with `--checkpoint-dir`.
- For detailed data preprocessing documentation, see [`data/README.md`](data/README.md).
- Update the notebooks as you iterate on feature engineering, especially when adding new data sources.
- Replace `report/proposal.pdf` with your actual proposal and future milestone reports, and document any new data assumptions there for reproducibility.
