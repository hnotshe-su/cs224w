# CS224W Datacenter Placement

## Overview
We are creating a graph such that US counties as the basic node in the graph and enrich each node with environmental, socioeconomic, and infrastructure signals sourced from recent public datasets. The graph is consumed by a Graph Neural Network (GNN) that learns how neighboring counties influence one another when selecting new datacenter locations. The updated pipeline fuses NOAA weather summaries, Census population estimates, housing and distance-to-metro metrics, electricity prices, available water (nice-to-have), and eGRID infrastructure indicators (powerplants, datacenters) before training a two-layer GCN that predicts regional suitability scores.

## Feature Set
The final county-level dataset (`data/processed/unaugmented_county_dataset.csv`) includes:

- **Geography:** Latitude, longitude, land area (km²), population density (per km²)
- **Climate:** Average temperature (NOAA), altitude (meters)
- **Economics:** Average income, unemployment rate (2020), housing costs, poverty rate
- **Energy Infrastructure:**
  - Total powerplant capacity (MW) per county
  - CO₂ intensity (lb/MWh) - generation-weighted average
  - Renewable energy share (0-1)
  - Electricity cost (cents/kWh) by state
- **Connectivity:**
  - Fiber coverage: 1000/100 Mbps and 100/20 Mbps service availability (FCC)
  - Ookla performance metrics: average download/upload speeds (Mbps), latency (ms)
- **Risk Assessment:**
  - NRI risk score (overall hazard risk)
  - EAL score (expected annual loss from disasters)
  - RESL score (resilience/recovery capability)
- **Target Label:** Binary indicator (1 if county has datacenters, 0 otherwise)

**Edge Features:** Counties connect to all bordering counties, and every edge carries a binary flag denoting whether the two endpoints belong to the same state. This encourages the GNN to separate intra-state relationships (shared regulation) from cross-state spillovers.

## Data Sources & Processing

### Step 1: Download Raw Datasets
Run `data/raw/download_datasets.py` to download all raw datasets from Google Drive:
```bash
python data/raw/download_datasets.py
```
This downloads datasets to `data/raw/datasets/` including:
- `counties_master.csv` - County master data with geography, climate, population, economics
- `powerplants.csv` - eGRID powerplant data
- `datacenters.csv` - Datacenter locations and capacity
- `fcc_broadband.csv` - FCC broadband coverage data
- `nri_hazard.csv` - FEMA National Risk Index data
- `2024-10-01_performance_fixed_tiles.zip` - Ookla connectivity performance data
- `counties.zip` - Census TIGER/Line county shapefiles

### Step 2: Clean Individual Datasets
Each clean script processes a specific dataset and outputs to `data/processed/cleaned_datasets/`:

1. **County Master** (`data/raw/clean_scripts/counties_master_clean.py`):
   - Extracts geography (land area, lat/lon), climate (temperature, altitude)
   - Processes population (2019) and density
   - Includes economics (income, poverty, housing costs)
   - Calculates unemployment rate (2020)
   - Output: `county_master_clean.csv`

2. **EIA Electricity Costs** (`data/raw/clean_scripts/counties_eia.py`):
   - Downloads 2024 Census TIGER/Line county shapefiles
   - Maps state-level electricity costs (cents/kWh) to counties
   - Output: `counties_eia_clean.csv`

3. **Powerplants** (`data/raw/clean_scripts/powerplant_clean.py`):
   - Aggregates eGRID powerplant data to county level
   - Calculates total capacity (MW), generation-weighted CO₂ intensity, renewable share
   - Handles missing FIPS codes and data quality issues
   - Output: `powerplants_clean.csv`

4. **Datacenters** (`data/raw/clean_scripts/datacenters_clean.py`):
   - Cleans datacenter location and capacity data
   - Extracts power capacity, facility space, site acreage
   - Output: `datacenters_clean.csv` (used for label creation)

5. **FCC Broadband** (`data/raw/clean_scripts/ffc_broadband_clean.py`):
   - Filters for county-level fiber business data
   - Extracts fiber coverage metrics (1000/100 Mbps and 100/20 Mbps)
   - Output: `fcc_clean.csv`

6. **Ookla Connectivity** (`data/raw/clean_scripts/ookla_clean.py`):
   - Loads Ookla fixed broadband performance tiles (2024 Q4)
   - Performs spatial join with county boundaries
   - Calculates weighted averages for download/upload speeds and latency
   - Output: `ookla_clean.csv`

7. **NRI Hazard Risk** (`data/raw/clean_scripts/nri_hazard_clean.py`):
   - Extracts FEMA National Risk Index scores
   - Includes risk score, expected annual loss (EAL), and resilience (RESL) scores
   - Output: `nri_hazard_clean.csv`

### Step 3: Merge All Datasets
Run `data/processed/merge_clean_script.py` to combine all cleaned datasets:
```bash
python data/processed/merge_clean_script.py
```

This script:
- Merges all cleaned datasets on `GEOID` (5-digit FIPS code)
- Creates binary label: 1 if county has datacenters, 0 otherwise
- Applies domain-knowledge-based missing value imputation:
  - **Powerplant data (~81% missing)**: Fill with 0 (no powerplant = 0 capacity)
  - **Ookla connectivity (~0.3% missing)**: Fill with state/national median
  - **Electricity cost (~0.3% missing)**: Fill with national median
  - **Unemployment rate (~0.2% missing)**: Fill with state/national median
  - **Fiber coverage (~0.06% missing)**: Fill with 0 (no service)
  - **NRI risk scores (~0.06% missing)**: Fill with national median
  - **Poverty rate (<0.1% missing)**: Fill with state/national median
- Output: `data/processed/unaugmented_county_dataset.csv`

### Complete Preprocessing Pipeline
To run the entire preprocessing pipeline:
```bash
# 1. Download raw datasets
python data/raw/download_datasets.py

# 2. Clean individual datasets
python data/raw/clean_scripts/counties_master_clean.py
python data/raw/clean_scripts/counties_eia.py
python data/raw/clean_scripts/powerplant_clean.py
python data/raw/clean_scripts/datacenters_clean.py
python data/raw/clean_scripts/ffc_broadband_clean.py
python data/raw/clean_scripts/ookla_clean.py
python data/raw/clean_scripts/nri_hazard_clean.py

# 3. Merge all datasets
python data/processed/merge_clean_script.py
```

The final merged dataset (`unaugmented_county_dataset.csv`) is the canonical node feature table fed to the trainer.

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
4. Run the preprocessing pipeline (see "Data Sources & Processing" section above) to generate `data/processed/unaugmented_county_dataset.csv`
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
- The preprocessing pipeline uses domain-knowledge-based imputation strategies (see `merge_clean_script.py` for details). Missing values are handled appropriately for each feature type.
- Update the notebooks as you iterate on feature engineering, especially when adding new data sources.
- Replace `report/proposal.pdf` with your actual proposal and future milestone reports, and document any new data assumptions there for reproducibility.
