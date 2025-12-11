# CS224W Datacenter Placement

Project for modeling US county suitability for datacenters with two tracks:
- **Homogeneous node classification:** counties + border edges with a GCN that predicts whether a county hosts a datacenter.
- **Heterogeneous link prediction:** counties, datacenters, and powerplants node types with an RGCN that predicts datacenter→county links.

## Repository Layout (updated)
- `data/`
  - `raw/`: Downloads (`download_datasets.py`) and cleaners in `raw_to_clean_scripts/`.
  - `cleaned/`: Clean CSVs and scripts that turn cleaned tables into processed features.
  - `processed/`:
    - `homogeneous_data/`: county feature tables + border adjacency (`adjacency.npz`).
    - `heterogeneous_data/`: normalized feature tables and edge builders for the heterograph.
  - `model/`:
    - `homogeneous/`: cached PyG graphs (`county_graph.pt`, `county_graph_augmented.pt`) and `split_indices.pt`.
    - `hetero/`: cached hetero graph (`hetero_graph.pt`), edges (`graph_edges.npz`), features, splits, and `node_mappings.json`.
- `src/`: training and model code (`gcn_model.py`, `rcgn_model.py`, `mlp_teacher_model.py`, `datasets.py`, `load_hetero_graph.py`, `train.py`, `utils.py`).
- `experiments/`: notebooks and saved results.
  - `01_homogeneous_classification/` (GCN baselines, reweighting, weak supervision).
  - `02_hetero_link/` (heterograph link prediction pipeline).
- `results/` and `experiments/**/results/`: JSON histories, classification reports, and confusion matrices.
- `run.sh`: wrapper that runs `uv run python -m src.train`.

## Data pipeline (high level)
1. **Download raw data:** `python data/raw/download_datasets.py`.
2. **Clean raw tables:** run scripts in `data/raw/raw_to_clean_scripts/` (one per source).
3. **Build processed features:**
   - Homogeneous features/adjacency: scripts in `data/cleaned/homo_cleaned_to_processed_scripts/` → `data/processed/homogeneous_data/`.
   - Heterogeneous features: normalization scripts in `data/processed/heterogeneous_data/normalize_scripts/`, then `build_features.py` and `build_edges.py` to create `data/model/hetero/`.
4. **Cached artifacts:** ready-to-train graphs live in `data/model/homogeneous/` and `data/model/hetero/` to skip recomputation.

See `data/README.md` for detailed column/transform notes.

## Homogeneous node classification (counties only)
- Data: `data/model/homogeneous/county_graph.pt` (and `county_graph_augmented.pt` for experiments), with train/val/test masks in `split_indices.pt`.
- Model: `src/gcn_model.py` + training loop in `src/train.py`.
- Quick run (uses cached graph):
  ```bash
  ./run.sh --graph data/model/homogeneous/county_graph.pt --device cpu
  ```
  Use `./run.sh --help` for options such as `--hidden`, `--dropout`, `--lr`, `--patience`, and `--val-split`.
- Notebooks: end-to-end pipelines and ablations in `experiments/01_homogeneous_classification/notebooks/GCN_pipeline.ipynb` and `03_weak_supervison_gcn_training.ipynb`.
- Results: baseline, class-reweighting, and weak-supervision reports under `experiments/01_homogeneous_classification/results/`.

## Heterogeneous link prediction (datacenter ↔ county)
- Graph: `data/model/hetero/hetero_graph.pt` built from `graph_edges.npz` and normalized feature `.npy` files under `data/model/hetero/features/`.
- Splits: `data/model/hetero/hetero_splits.pt`; node mappings in `node_mappings.json`.
- Model: RGCN encoder and link predictor in `src/rcgn_model.py`; loader utilities in `src/load_hetero_graph.py`.
- Notebook: full training/eval flow in `experiments/02_hetero_link/notebooks/00_full_pipeline.ipynb` (constructs graph if cache is missing, trains link predictor, logs metrics to `experiments/02_hetero_link/results/`).

## Environment
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh   # install uv
uv sync --python 3.11
# run commands with uv-managed env
./run.sh --help
```

## Reproducing results
- Prefer the cached graphs in `data/model/**` to match the reported runs.
- For clean rebuilds, rerun the data steps above, then re-execute the notebooks in `experiments/`.
- Saved metrics and confusion matrices are under the corresponding `experiments/**/results/` folders for comparison.
