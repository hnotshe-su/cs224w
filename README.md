# CS224W Datacenter Placement

## Project Summary

This project models US county suitability for datacenter placement using Graph Neural Networks (GNNs). The goal is to predict optimal locations for datacenters by leveraging spatial, economic, and infrastructure features across US counties. The project explores two complementary approaches:

1. **Homogeneous Node Classification:** Uses a Graph Convolutional Network (GCN) on a homogeneous graph where nodes represent counties (connected by shared borders) to classify whether a county hosts a datacenter. This approach incorporates techniques like class reweighting and weak supervision to handle class imbalance.

2. **Heterogeneous Link Prediction:** Uses a Relational Graph Convolutional Network (RGCN) on a heterogeneous graph with multiple node types (counties, datacenters, powerplants) to predict potential datacenter→county links, capturing relationships between infrastructure and geographic regions.

**Note:** This repository contains the data pipeline, model implementations, and processed data for reproducing the project. Model training and experiments are conducted in Google Colab notebooks (links will be provided). This repo serves as the source for data reproduction and supplemental information.

**Colabs**: 

[GCN Training Pipeline](https://drive.google.com/file/d/1Sy8nw6dbg-tYUhGv2QIhSpXXmxQT9yRI/view?usp=drive_link)

[RGCN Training Pipeline](https://drive.google.com/file/d/1Mh7D7kOizVrhyXtCz23Y4HOwrt1Mc7-1/view?usp=drive_link) 

## Repository Layout

- `data/`
  - `raw/`: Downloads (`download_datasets.py`) and cleaners in `raw_to_clean_scripts/`.
  - `cleaned/`: Clean CSVs and scripts that turn cleaned tables into processed features.
    - `homo_cleaned_to_processed_scripts/`: scripts for homogeneous graph construction
    - `hetero_cleaned_to_processed_scripts/`: scripts for heterogeneous graph construction
- `src/`: Model implementations and utilities (`gcn_model.py`, `rcgn_model.py`, `mlp_teacher_model.py`, `weak_supervision.py`, `load_hetero_graph.py`, `utils.py`).
- `experiments/`: Processed data and cached artifacts for training experiments.
  - `Homogenous_GCN_Training/`: processed data for homogeneous GCN experiments
    - `processed_data/Models/`: cached graphs, splits, and adjacency matrices
  - `Heterogeneous_RGCN_Training/`: processed data for heterogeneous RGCN experiments
    - `processed_data/Models/`: cached heterogeneous graphs, features, splits, and node mappings
- `results/`: saved training histories, classification reports, and confusion matrices.

## Data Pipeline (High Level)

The data pipeline transforms raw datasets into graph structures ready for GNN training:

1. **Download raw data:** `python data/raw/download_datasets.py` downloads datasets from various sources (counties, datacenters, powerplants, broadband, hazard data, etc.).

2. **Clean raw tables:** Run scripts in `data/raw/raw_to_clean_scripts/` (one per source) to clean and standardize the data.

3. **Build processed features:**
   - **Homogeneous:** Scripts in `data/cleaned/homo_cleaned_to_processed_scripts/` merge county features, normalize, and create adjacency matrices from county borders.
   - **Heterogeneous:** Scripts in `data/cleaned/hetero_cleaned_to_processed_scripts/` normalize features for counties, datacenters, and powerplants, then build edges and construct the heterogeneous graph.

4. **Cached artifacts:** Processed graphs and features are saved in `experiments/*/processed_data/Models/` to skip recomputation.

See `data/README.md` for detailed column/transform notes.

## Homogeneous Node Classification (Counties Only)

Predicts whether a county hosts a datacenter using a GCN on a homogeneous graph of counties connected by shared borders.

- **Data:** Processed graphs and splits are available in `experiments/Homogenous_GCN_Training/processed_data/Models/`:
  - `county_graph.pt`: PyTorch Geometric graph with county nodes and border edges
  - `split_indices.pt`: train/validation/test splits
  - `adjacency.npz`: sparse adjacency matrix
- **Model:** GCN implementation in `src/gcn_model.py` with support for class reweighting and weak supervision via `src/weak_supervision.py`.
- **Training:** Training and evaluation are conducted in Google Colab notebooks (links will be provided). The notebooks cover:
  - Baseline GCN training
  - Class reweighting experiments
  - Weak supervision pipeline (MLP teacher → pseudo-labeling → student GCN)
- **Data for Colabs:** The processed graphs and splits in `experiments/Homogenous_GCN_Training/processed_data/Models/` can be uploaded to Google Colab or accessed via Google Drive for training.

## Heterogeneous Link Prediction (Datacenter ↔ County)

Predicts potential links between datacenters and counties using an RGCN on a heterogeneous graph with multiple node types.

- **Graph:** Processed heterogeneous graph and features are available in `experiments/Heterogeneous_RGCN_Training/processed_data/Models/`:
  - `hetero_graph.pt`: PyTorch Geometric heterogeneous graph
  - `graph_edges.npz`: edge data for constructing the graph
  - `hetero_splits.pt`: train/validation/test splits for link prediction
  - `node_mappings.json`: mappings between node IDs and entity names
  - `features/`: normalized feature arrays for counties, datacenters, and powerplants
- **Model:** RGCN encoder and link predictor in `src/rcgn_model.py`; graph loading utilities in `src/load_hetero_graph.py`.
- **Training:** Training and evaluation are conducted in Google Colab notebooks (links will be provided). The notebooks handle:
  - Graph construction from processed features
  - RGCN training for link prediction
  - Evaluation and metric logging
- **Data for Colabs:** The processed graphs and features in `experiments/Heterogeneous_RGCN_Training/processed_data/Models/` can be uploaded to Google Colab or accessed via Google Drive for training.

## Environment Setup

This repository is primarily for data reproduction. To set up the environment for running data processing scripts:

```bash
# Install uv (Python package manager)
curl -LsSf https://astral.sh/uv/install.sh | sh

# Sync dependencies (Python 3.11)
uv sync --python 3.11
```

For model training and experiments, use the Google Colab notebooks (links will be provided). The Colab notebooks will include instructions for accessing the processed data from this repository.

## Reproducing Data and Running Experiments

**This repository is for reproducing the data pipeline and providing supplemental information. Model training is conducted in Google Colab notebooks (links will be provided).**

### Reproducing the Data Pipeline

1. **Using preprocessed data (recommended):** The processed graphs and features are already available in:
   - `experiments/Homogenous_GCN_Training/processed_data/Models/`
   - `experiments/Heterogeneous_RGCN_Training/processed_data/Models/`
   
   These can be directly used in the Google Colab notebooks or uploaded to Google Drive for access.

2. **Rebuilding from scratch:** If you need to rebuild the data:
   - Follow the data pipeline steps above
   - The processed data will be saved in the `experiments/` directories
   - Upload the processed data to Google Drive or directly to Colab for use in the training notebooks

### Running Experiments

- **Training notebooks:** Google Colab links will be provided for:
  - Homogeneous GCN training (baseline, class reweighting, weak supervision): [GCN Training Pipeline](https://drive.google.com/file/d/1Sy8nw6dbg-tYUhGv2QIhSpXXmxQT9yRI/view?usp=drive_link)
  - Heterogeneous RGCN link prediction training: [RGCN Training Pipeline](https://drive.google.com/file/d/1Mh7D7kOizVrhyXtCz23Y4HOwrt1Mc7-1/view?usp=drive_link) 
- **Data access:** The Colab notebooks will include instructions for accessing the processed data from this repository (via Google Drive upload or direct download).
