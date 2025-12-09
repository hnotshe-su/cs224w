# Data Preprocessing Pipeline

This directory contains all scripts and data for preprocessing county-level datasets for the datacenter placement prediction model.

## Directory Structure

```
data/
├── raw/                          # Raw datasets and download scripts
│   ├── datasets/                 # Immutable, as downloaded
│   │   ├── counties_master.csv
│   │   ├── datacenters.csv
│   │   ├── fcc_broadband.csv
│   │   ├── nri_hazard.csv
│   │   ├── powerplants.csv
│   │   └── 2024-10-01_performance_fixed_tiles.zip
│   ├── county_adjacency_raw.txt  # Raw county adjacency data
│   └── clean_scripts/            # Scripts that turn raw -> interim
│       ├── counties_eia.py
│       ├── counties_master_clean.py
│       ├── datacenters_clean.py
│       ├── ffc_broadband_clean.py
│       ├── nri_hazard_clean.py
│       ├── ookla_clean.py
│       └── powerplant_clean.py
│
├── interim/                      # One cleaned table per source
│   ├── counties_eia_clean.csv
│   ├── county_master_clean.csv
│   ├── datacenters_clean.csv
│   ├── fcc_clean.csv
│   ├── nri_hazard_clean.csv
│   ├── ookla_clean.csv
│   └── powerplants_clean.csv
│
├── processed/                    # Merged and feature-engineered datasets
│   ├── merge_clean_script.py    # raw/interim -> processed master
│   ├── feature_engineering.py   # Feature normalization and engineering
│   ├── convert_adjacency_to_csv.py  # Convert adjacency.npz to edge list CSV
│   ├── unaugmented_county_dataset.csv  # Merged dataset (raw features)
│   ├── unaugmented_county_dataset_normalized.csv  # Normalized dataset (for modeling)
│   ├── unaugmented_county_dataset_normalization_metadata.json  # Normalization metadata
│   ├── adjacency.npz            # Sparse adjacency matrix (legacy)
│   └── county_adjacency_edges.csv   # Edge list for homogeneous graph
│
└── model/                        # Model-ready data and splits
    ├── homogeneous/              # Part 1: GCN node classification
    │   ├── graph.pt             # PyG Data: counties + border edges
    │   ├── node_features.npy    # (optional) cached feature matrix
    │   ├── splits/
    │   │   ├── train_nodes.csv
    │   │   ├── val_nodes.csv
    │   │   └── test_nodes.csv
    │   └── README.md
    └── hetero/                   # Part 2: RGCN link prediction
        ├── graph.pt             # PyG HeteroData: counties, dcs, plants
        ├── node_features/
        │   ├── county_features.npy
        │   ├── dc_features.npy
        │   └── plant_features.npy
        ├── splits/
        │   ├── train_dc_county_edges.csv
        │   ├── val_dc_county_edges.csv
        │   └── test_dc_county_edges.csv
        └── README.md
```

## Feature Set

The final county-level dataset (`processed/unaugmented_county_dataset.csv`) includes:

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

## Preprocessing Pipeline

### Step 1: Download Raw Datasets

Run `raw/download_datasets.py` to download all raw datasets from Google Drive:

```bash
python data/raw/download_datasets.py
```

This downloads datasets to `raw/datasets/` including:
- `counties_master.csv` - County master data with geography, climate, population, economics
- `powerplants.csv` - eGRID powerplant data
- `datacenters.csv` - Datacenter locations and capacity
- `fcc_broadband.csv` - FCC broadband coverage data
- `nri_hazard.csv` - FEMA National Risk Index data
- `2024-10-01_performance_fixed_tiles.zip` - Ookla connectivity performance data
- `counties.zip` - Census TIGER/Line county shapefiles

### Step 2: Clean Individual Datasets

Each clean script processes a specific dataset and outputs to `interim/`:

#### 1. County Master (`raw/clean_scripts/counties_master_clean.py`)

Extracts and processes county-level features from the master dataset:
- **Geography:** Land area (km²), latitude, longitude
- **Climate:** Average temperature (NOAA), altitude (meters)
- **Population:** Population (2019), population density (per km²)
- **Economics:** Average income, poverty rate, housing costs
- **Labor Market:** Unemployment rate (2020) calculated from BLS data

**Output:** `interim/county_master_clean.csv`

#### 2. EIA Electricity Costs (`raw/clean_scripts/counties_eia.py`)

Downloads 2024 Census TIGER/Line county shapefiles and maps state-level electricity costs:
- Downloads county shapefiles from Census Bureau
- Maps FIPS codes to state abbreviations
- Assigns state-level electricity costs (cents/kWh) to each county
- Includes all US states and territories

**Output:** `interim/counties_eia_clean.csv`

#### 3. Powerplants (`raw/clean_scripts/powerplant_clean.py`)

Aggregates eGRID powerplant data to county level:
- Extracts plant-level features: capacity (MW), net generation (MWh), CO₂ intensity
- Calculates renewable generation and share
- Aggregates to county level using GEOID (5-digit FIPS)
- Computes generation-weighted average CO₂ intensity
- Handles missing FIPS codes and data quality issues
- Caps extreme CO₂ intensity outliers (99th percentile)

**Output:** `interim/powerplants_clean.csv`

**Columns:**
- `GEOID`: 5-digit county FIPS code
- `state_abbr`: State abbreviation
- `total_capacity_mw`: Sum of all plant capacities in county
- `co2_intensity_lb_per_mwh`: Generation-weighted average CO₂ intensity
- `renewable_share`: Fraction of generation from renewable sources (0-1)

#### 4. Datacenters (`raw/clean_scripts/datacenters_clean.py`)

Cleans datacenter location and capacity data:
- Extracts datacenter locations with GEOID (county FIPS)
- Processes power capacity (MW), facility space (sqft), site acreage
- Includes location coordinates, stage, and provider information
- Used primarily for creating the binary label (counties with/without datacenters)

**Output:** `interim/datacenters_clean.csv`

#### 5. FCC Broadband (`raw/clean_scripts/ffc_broadband_clean.py`)

Processes FCC broadband coverage data:
- Filters for county-level fiber business data (datacenters are commercial facilities)
- Extracts fiber coverage metrics:
  - `Fiber_1000_100_cov`: Coverage for 1000/100 Mbps service
  - `Fiber_100_20_cov`: Coverage for 100/20 Mbps service

**Output:** `interim/fcc_clean.csv`

#### 6. Ookla Connectivity (`raw/clean_scripts/ookla_clean.py`)

Processes Ookla fixed broadband performance data:
- Loads Ookla performance tiles for 2024 Q4 (fixed broadband)
- Performs spatial join with county boundaries from Census TIGER/Line
- Calculates weighted averages (using test counts as weights) for:
  - Average download speed (Mbps)
  - Average upload speed (Mbps)
  - Average latency (ms)

**Output:** `interim/ookla_clean.csv`

**Note:** This script can download data automatically if not found locally, or use existing zip/parquet files.

#### 7. NRI Hazard Risk (`raw/clean_scripts/nri_hazard_clean.py`)

Extracts FEMA National Risk Index scores:
- Extracts county-level risk scores from FEMA NRI dataset
- Includes:
  - `risk_score`: Overall hazard risk
  - `eal_score`: Expected annual loss from disasters
  - `resl_score`: Resilience/recovery capability

**Output:** `interim/nri_hazard_clean.csv`

### Step 3: Merge All Datasets

Run `processed/merge_clean_script.py` to combine all cleaned datasets:

```bash
python data/processed/merge_clean_script.py
```

This script:
1. **Loads all cleaned datasets** from `interim/`
2. **Merges on GEOID** (5-digit FIPS code) using left joins
3. **Creates binary label**: 1 if county has datacenters, 0 otherwise
4. **Applies domain-knowledge-based missing value imputation** (see below)
5. **Selects and renames columns** to final schema
6. **Casts numeric types** appropriately
7. **Outputs final dataset**: `processed/unaugmented_county_dataset.csv`

#### Missing Value Imputation Strategy

The merge script applies domain-knowledge-based imputation strategies:

| Feature | Missing % | Strategy | Rationale |
|---------|-----------|----------|-----------|
| **Powerplant data** | ~81% | Fill with 0 | No powerplant = 0 capacity (semantically meaningful) |
| **Ookla connectivity** | ~0.3% | State/national median | Rural counties may lack samples; state-level aggregation accounts for regional infrastructure |
| **Electricity cost** | ~0.3% | National median | Costs relatively consistent within country |
| **Unemployment rate** | ~0.2% | State/national median | Employment varies by state economic conditions |
| **Fiber coverage** | ~0.06% | Fill with 0 | FCC suppresses data in small counties; missing generally signals no service |
| **NRI risk scores** | ~0.06% | National median | Risk scores comparable across regions |
| **Poverty rate** | <0.1% | State/national median | Poverty correlates with state-level economic conditions |

**Output:** `processed/unaugmented_county_dataset.csv`

### Step 4: Feature Engineering and Normalization

Run `processed/feature_engineering.py` to normalize features for machine learning:

```bash
python data/processed/feature_engineering.py
```

This script transforms the merged dataset into a normalized format suitable for GNN training:

#### Transformations Applied

1. **Geographic Encoding:**
   - Converts latitude/longitude to sine/cosine representations (sin_lat, cos_lat, sin_lon, cos_lon)
   - Preserves spatial relationships while avoiding coordinate discontinuities
   - Values are in [-1, 1] range; not further standardized

2. **Powerplant Binary Indicator:**
   - Creates `has_power_plant` binary feature (1 if county has powerplant, 0 otherwise)
   - Not standardized (already binary)

3. **Log Transformation:**
   - Applies log1p (log(1 + x)) to heavy-tailed features to reduce skewness:
     - `land_area_km2`, `population_2019`, `population_density_per_km2`
     - `avg_income`, `total_capacity_mw`
     - `avg_download_mbps`, `avg_upload_mbps`
   - Log-transformed features are then standardized

4. **Standardization:**
   - All numeric features (log-transformed and direct) are standardized using `StandardScaler`
   - Features are transformed to have mean 0 and standard deviation 1
   - Includes: temperature, altitude, unemployment, housing costs, poverty rate, CO₂ intensity, renewable share, electricity cost, fiber coverage, latency, risk scores, and all log-transformed features

#### Output Files

- **`unaugmented_county_dataset_normalized.csv`**: Normalized dataset with ID columns, target label, and normalized feature columns ready for GNN training
- **`unaugmented_county_dataset_normalization_metadata.json`**: Complete documentation of:
  - Feature column names used for modeling
  - Transformation applied to each feature
  - StandardScaler parameters (mean and scale) for reproducibility

#### Feature Columns for Modeling

The normalized dataset includes:
- Geographic features: `sin_lat`, `cos_lat`, `sin_lon`, `cos_lon`
- Binary features: `has_power_plant`
- Standardized direct features: temperature, altitude, unemployment, housing, poverty, CO₂ intensity, renewable share, electricity cost, fiber coverage, latency, risk scores
- Standardized log features: log-transformed versions of area, population, income, capacity, and connectivity metrics

**Output:** `processed/unaugmented_county_dataset_normalized.csv`

### Step 5: Convert Adjacency Matrix to Edge List

Optionally, convert the adjacency matrix to an edge list CSV:

```bash
python data/processed/convert_adjacency_to_csv.py
```

This converts `adjacency.npz` (sparse matrix format) to `county_adjacency_edges.csv` (edge list format) for easier inspection and alternative graph construction methods.

**Output:** `processed/county_adjacency_edges.csv`

### Step 6: Model Data Preparation

Graph objects and train/validation/test splits should be created and saved to `model/`:

- **Homogeneous graph** (`model/homogeneous/graph.pt`): PyTorch Geometric `Data` object for node classification
- **Heterogeneous graph** (`model/hetero/graph.pt`): PyTorch Geometric `HeteroData` object for link prediction
- **Splits**: 
  - Node-level splits in `model/homogeneous/splits/` (CSV files with county FIPS codes or node indices)
  - Edge-level splits in `model/hetero/splits/` (CSV files with DC-county edges)

See `model/README.md` and the subdirectory READMEs for details on using these files.

## Complete Preprocessing Pipeline

To run the entire preprocessing pipeline from scratch:

```bash
# 1. Download raw datasets
python data/raw/download_datasets.py

# 2. Clean individual datasets (outputs to interim/)
python data/raw/clean_scripts/counties_master_clean.py
python data/raw/clean_scripts/counties_eia.py
python data/raw/clean_scripts/powerplant_clean.py
python data/raw/clean_scripts/datacenters_clean.py
python data/raw/clean_scripts/ffc_broadband_clean.py
python data/raw/clean_scripts/ookla_clean.py
python data/raw/clean_scripts/nri_hazard_clean.py

# 3. Merge all datasets (outputs to processed/)
python data/processed/merge_clean_script.py

# 4. Feature engineering and normalization (outputs to processed/)
python data/processed/feature_engineering.py

# 5. (Optional) Convert adjacency matrix to edge list
python data/processed/convert_adjacency_to_csv.py
```

The final normalized dataset (`processed/unaugmented_county_dataset_normalized.csv`) is the canonical node feature table fed to the GNN trainer. The normalization metadata JSON file contains all transformation parameters needed for reproducibility.

## Data Quality Notes

- **GEOID Format**: All datasets use 5-digit FIPS codes (state + county) as the primary key
- **Missing Values**: Handled using domain-knowledge-based imputation (see merge script documentation)
- **Data Sources**: All datasets are from public sources (Census, eGRID, FCC, Ookla, FEMA)
- **Temporal Coverage**: Most data is from 2020-2024, with some variation by source
- **Spatial Coverage**: All US counties and territories (3,144 counties total)

## Troubleshooting

- **Download failures**: Check internet connection and Google Drive folder accessibility
- **Missing dependencies**: Ensure geopandas, pandas, numpy, scikit-learn are installed
- **Memory issues**: Ookla processing can be memory-intensive; ensure sufficient RAM
- **Shapefile errors**: Verify `counties.zip` is properly extracted
