# Data Preprocessing Pipeline

This directory contains all scripts and data for preprocessing county-level datasets for the datacenter placement prediction model. This pipeline transforms raw datasets from multiple sources into normalized, model-ready features for Graph Neural Network training.

## Directory Structure

```
data/
├── raw/                                    # Raw datasets and download scripts
│   ├── datasets/                           # Immutable, as downloaded
│   │   ├── counties_master.csv
│   │   ├── datacenters.csv
│   │   ├── fcc_broadband.csv
│   │   ├── nri_hazard.csv
│   │   ├── powerplants.csv
│   │   └── 2024-10-01_performance_fixed_tiles.zip
│   ├── county_adjacency_raw.txt           # Raw county adjacency data
│   └── raw_to_clean_scripts/              # Scripts that turn raw -> cleaned
│       ├── counties_eia_clean.py
│       ├── counties_master_clean.py
│       ├── datacenters_clean.py
│       ├── datacenters_hetero_clean.py
│       ├── ffc_broadband_clean.py
│       ├── nri_hazard_clean.py
│       ├── ookla_clean.py
│       ├── powerplant_clean.py
│       └── powerplants_hetero_clean.py
│
├── cleaned/                                # One cleaned table per source (intermediate stage)
│   ├── counties_eia_clean.csv
│   ├── county_master_clean.csv
│   ├── datacenters_clean.csv
│   ├── fcc_clean.csv
│   ├── nri_hazard_clean.csv
│   ├── ookla_clean.csv
│   ├── powerplants_clean.csv
│   ├── homo_cleaned_to_processed_scripts/ # Scripts for homogeneous GCN pipeline
│   │   ├── merge_clean_script.py          # Merges all cleaned datasets
│   │   ├── normalize_merged.py            # Normalizes features for GCN
│   │   └── create_graph.py                # Creates PyG graph structure
│   └── hetero_cleaned_to_processed_scripts/ # Scripts for heterogeneous RGCN pipeline
│       ├── merge_counties.py              # Merges county features (no powerplants)
│       ├── build_features.py              # Builds normalized node features
│       ├── build_edges.py                 # Constructs heterogeneous edges
│       ├── build_graph.py                 # Creates PyG HeteroData graph
│       └── normalize_scripts/
│           ├── normalize_county_features.py
│           ├── normalize_datacenter_features.py
│           └── normalize_powerplant_features.py
│
└── experiments/                            # Model-ready data (output from processed scripts)
    ├── Homogenous_GCN_Training/
    │   └── processed_data/
    │       └── Data/
    │           ├── county_features.csv              # Merged unnormalized features
    │           ├── county_features_normalized.csv   # Normalized features for GCN
    │           └── county_features_normalization_metadata.json
    └── Heterogeneous_RGCN_Training/
        └── processed_data/
            └── Data/
                ├── unnormalized_features/
                │   ├── county_features.csv
                │   ├── datacenter_features.csv
                │   └── powerplant_features.csv
                ├── county_features_normalized.csv
                ├── datacenter_features_normalized.csv
                └── powerplant_features_normalized.csv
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

Each clean script processes a specific dataset and outputs to `data/cleaned/`:

**Important:** All cleaning scripts read from `data/raw/datasets/` and write to `data/cleaned/`.

#### 1. County Master (`raw/raw_to_clean_scripts/counties_master_clean.py`)

Extracts and processes county-level features from the master dataset:
- **Geography:** Land area (km²), latitude, longitude
- **Climate:** Average temperature (NOAA), altitude (meters)
- **Population:** Population (2019), population density (per km²)
- **Economics:** Average income, poverty rate, housing costs
- **Labor Market:** Unemployment rate (2020) calculated from BLS data

**Output:** `cleaned/county_master_clean.csv`

**Run command:**
```bash
python data/raw/raw_to_clean_scripts/counties_master_clean.py
```

#### 2. EIA Electricity Costs (`raw/raw_to_clean_scripts/counties_eia_clean.py`)

Downloads 2024 Census TIGER/Line county shapefiles and maps state-level electricity costs:
- Downloads county shapefiles from Census Bureau
- Maps FIPS codes to state abbreviations
- Assigns state-level electricity costs (cents/kWh) to each county
- Includes all US states and territories

**Output:** `cleaned/counties_eia_clean.csv`

**Run command:**
```bash
python data/raw/raw_to_clean_scripts/counties_eia_clean.py
```

#### 3. Powerplants (`raw/raw_to_clean_scripts/powerplant_clean.py`)

Aggregates eGRID powerplant data to county level:
- Extracts plant-level features: capacity (MW), net generation (MWh), CO₂ intensity
- Calculates renewable generation and share
- Aggregates to county level using GEOID (5-digit FIPS)
- Computes generation-weighted average CO₂ intensity
- Handles missing FIPS codes and data quality issues
- Caps extreme CO₂ intensity outliers (99th percentile)

**Output:** `cleaned/powerplants_clean.csv`

**Columns:**
- `GEOID`: 5-digit county FIPS code
- `state_abbr`: State abbreviation
- `total_capacity_mw`: Sum of all plant capacities in county
- `co2_intensity_lb_per_mwh`: Generation-weighted average CO₂ intensity
- `renewable_share`: Fraction of generation from renewable sources (0-1)

**Run command:**
```bash
python data/raw/raw_to_clean_scripts/powerplant_clean.py
```

#### 4. Datacenters (`raw/raw_to_clean_scripts/datacenters_clean.py`)

Cleans datacenter location and capacity data:
- Extracts datacenter locations with GEOID (county FIPS)
- Processes power capacity (MW), facility space (sqft), site acreage
- Includes location coordinates, stage, and provider information
- Used primarily for creating the binary label (counties with/without datacenters)

**Output:** `cleaned/datacenters_clean.csv`

**Run command:**
```bash
python data/raw/raw_to_clean_scripts/datacenters_clean.py
```

#### 5. FCC Broadband (`raw/raw_to_clean_scripts/ffc_broadband_clean.py`)

Processes FCC broadband coverage data:
- Filters for county-level fiber business data (datacenters are commercial facilities)
- Extracts fiber coverage metrics:
  - `Fiber_1000_100_cov`: Coverage for 1000/100 Mbps service
  - `Fiber_100_20_cov`: Coverage for 100/20 Mbps service

**Output:** `cleaned/fcc_clean.csv`

**Run command:**
```bash
python data/raw/raw_to_clean_scripts/ffc_broadband_clean.py
```

#### 6. Ookla Connectivity (`raw/raw_to_clean_scripts/ookla_clean.py`)

Processes Ookla fixed broadband performance data:
- Loads Ookla performance tiles for 2024 Q4 (fixed broadband)
- Performs spatial join with county boundaries from Census TIGER/Line
- Calculates weighted averages (using test counts as weights) for:
  - Average download speed (Mbps)
  - Average upload speed (Mbps)
  - Average latency (ms)

**Output:** `cleaned/ookla_clean.csv`

**Note:** This script can download data automatically if not found locally, or use existing zip/parquet files.

**Run command:**
```bash
python data/raw/raw_to_clean_scripts/ookla_clean.py
```

#### 7. NRI Hazard Risk (`raw/raw_to_clean_scripts/nri_hazard_clean.py`)

Extracts FEMA National Risk Index scores:
- Extracts county-level risk scores from FEMA NRI dataset
- Includes:
  - `risk_score`: Overall hazard risk
  - `eal_score`: Expected annual loss from disasters
  - `resl_score`: Resilience/recovery capability

**Output:** `cleaned/nri_hazard_clean.csv`

**Run command:**
```bash
python data/raw/raw_to_clean_scripts/nri_hazard_clean.py
```

### Step 3: Merge All Datasets

The project has **two separate merge pipelines** depending on the model type:

#### Option A: Homogeneous GCN Pipeline

For the homogeneous GCN node classification model, run:

```bash
python data/cleaned/homo_cleaned_to_processed_scripts/merge_clean_script.py
```

**What this script does:**

1. **Loads all cleaned datasets** from `data/cleaned/`:
   - `county_master_clean.csv` (base dataset)
   - `counties_eia_clean.csv` (electricity costs)
   - `powerplants_clean.csv` (power capacity, CO₂ intensity, renewable share)
   - `fcc_clean.csv` (fiber coverage)
   - `ookla_clean.csv` (internet speeds, latency)
   - `nri_hazard_clean.csv` (risk scores)
   - `datacenters_clean.csv` (for label creation)

2. **Merge Strategy - Sequential Left Joins:**
   - Starts with `county_master` as the base (all counties, ~3,144 rows)
   - Each subsequent dataset is merged using `pd.merge(..., on='GEOID', how='left')`
   - **Merge order:**
     1. EIA electricity cost data
     2. Powerplants data
     3. FCC broadband data
     4. Ookla connectivity data
     5. NRI hazard data
   - Left joins preserve all counties from the base dataset, even if some features are missing

3. **Label Creation:**
   - Creates binary `label` column: `1` if county has datacenters, `0` otherwise
   - Based on presence of GEOID in `datacenters_clean.csv`
   - Created **before** merging datacenters data (to avoid including datacenter-specific columns)

4. **Column Selection and Renaming:**
   - Selects specific columns from merged dataset
   - Maps original column names to standardized schema:
     - `GEOID` → `county_fips`
     - `Fiber_1000_100_cov` → `fiber_1000_100_cov`
     - `Avg_download_mbps` → `avg_download_mbps`
     - etc.
   - Reorders columns into logical groups: ID → Geography → Climate → Economics → Energy → Connectivity → Risk

5. **Data Type Casting:**
   - Ensures GEOID/county_fips is string type (preserves leading zeros)
   - Casts numeric columns to appropriate float/int types
   - Handles nullable integer types where appropriate

6. **Missing Value Imputation** (detailed below)

7. **Output:** `experiments/Homogenous_GCN_Training/processed_data/Data/county_features.csv`

**Expected Output:**
- One row per county (3,144 counties)
- ~27 columns: ID columns + label + feature columns
- All missing values imputed according to strategy below

#### Option B: Heterogeneous RGCN Pipeline

For the heterogeneous RGCN link prediction model, run:

```bash
python data/cleaned/hetero_cleaned_to_processed_scripts/merge_counties.py
```

**What this script does:**

1. **Loads county-related datasets** (same as Option A, but **excludes powerplants**):
   - `county_master_clean.csv`
   - `counties_eia_clean.csv`
   - `fcc_clean.csv`
   - `ookla_clean.csv`
   - `nri_hazard_clean.csv`
   
   **Note:** Powerplants are handled separately as a different node type in the heterogeneous graph.

2. **Merge Strategy - Same sequential left joins** as Option A

3. **Column Selection:**
   - Slightly different column naming (e.g., `population_density_per_km2` → `population_density`)
   - Excludes powerplant-related columns (handled separately)

4. **Data Cleaning:**
   - Validates GEOID format (5 digits, zero-padded)
   - Clips negative values to 0 (except lat/lon/temp which can be negative)
   - Clips percentages/rates to valid ranges (0-1 or 0-100)

5. **Missing Value Imputation** (same strategies as Option A)

6. **Output:** `experiments/Heterogeneous_RGCN_Training/processed_data/Data/unnormalized_features/county_features.csv`

**Key Difference:** This pipeline separates county, datacenter, and powerplant features into separate files for heterogeneous graph construction.

#### Missing Value Imputation Strategy

Both merge scripts apply the same domain-knowledge-based imputation strategies. The strategies are applied **in order**, with fallbacks when needed.

**Detailed Imputation Process:**

| Feature Category | Columns | Missing % | Strategy | Fallback | Rationale |
|-----------------|---------|-----------|----------|----------|-----------|
| **Powerplant/Energy** | `total_capacity_mw`, `co2_intensity_lb_per_mwh`, `renewable_share` | ~81% | Fill with `0.0` | None | Counties without powerplants have 0 capacity (semantically meaningful, not missing data) |
| **Ookla Connectivity** | `avg_download_mbps`, `avg_upload_mbps`, `avg_latency_ms` | ~0.3% | State median | National median | Rural counties may lack Speedtest samples; state-level accounts for regional infrastructure |
| **Electricity Cost** | `electricity_cost_cents_per_kwh` | ~0.3% | State median | National median | Costs vary by state but relatively consistent within state |
| **Unemployment Rate** | `unemployment_rate_2020` | ~0.2% | State median | National median | Employment conditions vary by state economic policies |
| **Fiber Coverage** | `fiber_1000_100_cov`, `fiber_100_20_cov` | ~0.06% | Fill with `0.0` | None | FCC suppresses data in very small counties; missing = no service reported |
| **NRI Risk Scores** | `risk_score`, `eal_score`, `resl_score` | ~0.06% | National median | None | Risk scores are comparable across regions; national median is reasonable |
| **Poverty Rate** | `poverty_rate` | <0.1% | State median | National median | Poverty correlates with state-level economic conditions |

**Imputation Implementation Details:**

1. **Hierarchical Median (State → National):**
   ```python
   # Extract state FIPS from GEOID (first 2 digits)
   df['state_fips'] = df['GEOID'].str[:2]
   
   # Calculate state medians
   state_medians = df.groupby('state_fips')[col].median()
   
   # Fill missing values with state median
   df[col] = df[col].fillna(df['state_fips'].map(state_medians))
   
   # Fallback to national median for remaining missing values
   national_median = df[col].median()
   df[col] = df[col].fillna(national_median)
   ```

2. **Constant Fill (0.0):**
   ```python
   df[col] = df[col].fillna(0.0)
   ```

3. **National Median Only:**
   ```python
   df[col] = df[col].fillna(df[col].median())
   ```

**Why This Approach:**

- **Preserves semantic meaning:** Powerplant columns filled with 0 indicate "no powerplant" rather than missing data
- **Maintains geographic context:** State-level medians account for regional differences (economic conditions, infrastructure)
- **Handles edge cases:** Rural counties with no Ookla samples get state-level estimates
- **Transparent and reproducible:** All imputation logic is documented in the script

**Verification:**
- Both scripts print detailed imputation reports showing:
  - Missing counts before/after imputation
  - Which strategy was applied
  - Success rate (typically 100%)
- Final dataset should have **zero missing values** in all feature columns

### Step 4: Feature Engineering and Normalization

After merging, features must be normalized for machine learning models. The normalization process differs between homogeneous and heterogeneous pipelines.

#### Option A: Homogeneous GCN Normalization

Run the normalization script for the homogeneous pipeline:

```bash
python data/cleaned/homo_cleaned_to_processed_scripts/normalize_merged.py
```

**Input:** `experiments/Homogenous_GCN_Training/processed_data/Data/county_features.csv`  
**Output:** `experiments/Homogenous_GCN_Training/processed_data/Data/county_features_normalized.csv`

This script transforms the merged dataset into a normalized format suitable for GNN training:

**Transformations Applied (Step-by-Step):**

1. **Geographic Encoding:**
   - **Input:** `latitude_deg`, `longitude_deg` (raw degrees)
   - **Process:** 
     - Converts to radians: `lat_rad = radians(latitude_deg)`, `lon_rad = radians(longitude_deg)`
     - Creates sine/cosine features: `sin_lat = sin(lat_rad)`, `cos_lat = cos(lat_rad)`, etc.
   - **Output:** `sin_lat`, `cos_lat`, `sin_lon`, `cos_lon` (values in [-1, 1])
   - **Rationale:** Preserves spatial relationships while avoiding coordinate discontinuities at ±180° longitude
   - **Note:** These features are **NOT** further standardized (already bounded)

2. **Powerplant Binary Indicator:**
   - **Input:** `total_capacity_mw`
   - **Process:** `has_power_plant = (total_capacity_mw > 0).astype(int)`
   - **Output:** Binary feature (0 or 1)
   - **Rationale:** Captures presence/absence of power infrastructure as a discrete feature
   - **Note:** Not standardized (already binary)

3. **Log Transformation (for heavy-tailed distributions):**
   - **Features transformed:** `land_area_km2`, `population_2019`, `population_density_per_km2`, `avg_income`, `total_capacity_mw`, `avg_download_mbps`, `avg_upload_mbps`
   - **Process:** `log_feature = log1p(original_feature) = log(1 + max(original_feature, 0))`
   - **Output:** New columns with `_log` suffix (e.g., `population_2019_log`)
   - **Rationale:** Reduces skewness in heavy-tailed distributions (population, income, etc.)
   - **Safety:** Clips values at 0 before log to avoid log(negative)

4. **Standardization (Mean 0, Std 1):**
   - **Features standardized:**
     - **Direct features:** `avg_temp_noaa`, `altitude_m`, `unemployment_rate_2020`, `housing_costs`, `poverty_rate`, `co2_intensity_lb_per_mwh`, `renewable_share`, `electricity_cost_cents_per_kwh`, `fiber_1000_100_cov`, `fiber_100_20_cov`, `avg_latency_ms`, `risk_score`, `eal_score`, `resl_score`
     - **Log-transformed features:** All `*_log` columns created in step 3
   - **Process:** Uses `sklearn.preprocessing.StandardScaler`
     ```python
     scaler = StandardScaler()
     scaled_values = scaler.fit_transform(X)
     # scaled_value = (original_value - mean) / std
     ```
   - **Output:** All features have mean=0, std=1 across the dataset
   - **Rationale:** Ensures features are on similar scales for neural network training

**Output Files:**

1. **`county_features_normalized.csv`**: 
   - Contains: ID columns (`county_fips`, `county_name`, `state_abbr`) + target (`label`) + all normalized feature columns
   - Ready for GNN training
   - Raw columns (like `latitude_deg`, `longitude_deg`) are preserved for reference but not used as model features

2. **`county_features_normalization_metadata.json`**: 
   - Complete documentation of:
     - ID and target column names
     - List of feature columns used for modeling
     - Transformation applied to each column (log, standardization, etc.)
     - StandardScaler parameters (mean and scale) for each standardized feature
   - **Critical for reproducibility:** Contains all transformation parameters needed to normalize new data

**Final Feature Set for Modeling:**

The normalized dataset includes the following feature columns (excluding ID and target):

1. **Geographic features (4):** `sin_lat`, `cos_lat`, `sin_lon`, `cos_lon`
2. **Binary features (1):** `has_power_plant`
3. **Standardized direct features (13):** 
   - Climate: `avg_temp_noaa`, `altitude_m`
   - Economics: `unemployment_rate_2020`, `housing_costs`, `poverty_rate`
   - Energy: `co2_intensity_lb_per_mwh`, `renewable_share`, `electricity_cost_cents_per_kwh`
   - Connectivity: `fiber_1000_100_cov`, `fiber_100_20_cov`, `avg_latency_ms`
   - Risk: `risk_score`, `eal_score`, `resl_score`
4. **Standardized log features (7):** 
   - `land_area_km2_log`, `population_2019_log`, `population_density_per_km2_log`, `avg_income_log`, `total_capacity_mw_log`, `avg_download_mbps_log`, `avg_upload_mbps_log`

**Total:** ~25 normalized feature columns ready for GCN training

#### Option B: Heterogeneous RGCN Normalization

For the heterogeneous pipeline, normalization is performed separately for each node type:

```bash
# Normalize county features
python data/cleaned/hetero_cleaned_to_processed_scripts/normalize_scripts/normalize_county_features.py

# Normalize datacenter features
python data/cleaned/hetero_cleaned_to_processed_scripts/normalize_scripts/normalize_datacenter_features.py

# Normalize powerplant features
python data/cleaned/hetero_cleaned_to_processed_scripts/normalize_scripts/normalize_powerplant_features.py
```

Each script applies similar transformations (log transforms, standardization) tailored to the specific node type's feature distributions.

### Step 5: Graph Construction

After normalization, graph structures must be built for GNN training:

#### Option A: Homogeneous Graph

```bash
python data/cleaned/homo_cleaned_to_processed_scripts/create_graph.py
```

This script:
- Loads normalized county features
- Loads county adjacency data (from `data/raw/county_adjacency_raw.txt`)
- Creates PyTorch Geometric `Data` object with:
  - Node features: normalized county features
  - Edge index: county adjacency (shared borders)
  - Node labels: binary datacenter presence indicator
- Creates train/validation/test splits
- Saves graph and splits to experiment directory

#### Option B: Heterogeneous Graph

```bash
# Build edge lists
python data/cleaned/hetero_cleaned_to_processed_scripts/build_edges.py

# Build normalized feature matrices
python data/cleaned/hetero_cleaned_to_processed_scripts/build_features.py

# Construct heterogeneous graph
python data/cleaned/hetero_cleaned_to_processed_scripts/build_graph.py
```

This pipeline:
- Builds edges between counties, datacenters, and powerplants
- Creates normalized feature matrices for each node type
- Constructs PyTorch Geometric `HeteroData` object with:
  - Multiple node types: counties, datacenters, powerplants
  - Multiple edge types: county↔county (adjacency), datacenter→county (location), powerplant→county (location)
  - Node features for each type
- Creates train/validation/test splits for link prediction
- Saves graph, features, and splits to experiment directory

## Complete Preprocessing Pipeline

### Homogeneous GCN Pipeline (Full Reproduction)

To run the entire preprocessing pipeline from scratch for the homogeneous GCN model:

```bash
# ============================================
# Step 1: Download Raw Datasets
# ============================================
python data/raw/download_datasets.py

# ============================================
# Step 2: Clean Individual Datasets
# (Outputs to data/cleaned/)
# ============================================
python data/raw/raw_to_clean_scripts/counties_master_clean.py
python data/raw/raw_to_clean_scripts/counties_eia_clean.py
python data/raw/raw_to_clean_scripts/powerplant_clean.py
python data/raw/raw_to_clean_scripts/datacenters_clean.py
python data/raw/raw_to_clean_scripts/ffc_broadband_clean.py
python data/raw/raw_to_clean_scripts/ookla_clean.py
python data/raw/raw_to_clean_scripts/nri_hazard_clean.py

# ============================================
# Step 3: Merge All Datasets
# (Outputs to experiments/Homogenous_GCN_Training/processed_data/Data/county_features.csv)
# ============================================
python data/cleaned/homo_cleaned_to_processed_scripts/merge_clean_script.py

# ============================================
# Step 4: Normalize Features
# (Outputs normalized CSV and metadata JSON)
# ============================================
python data/cleaned/homo_cleaned_to_processed_scripts/normalize_merged.py

# ============================================
# Step 5: Build Graph Structure
# (Outputs PyG Data object and splits)
# ============================================
python data/cleaned/homo_cleaned_to_processed_scripts/create_graph.py
```

**Expected Outputs:**
- `data/cleaned/*.csv` - Cleaned intermediate datasets
- `experiments/Homogenous_GCN_Training/processed_data/Data/county_features.csv` - Merged unnormalized features
- `experiments/Homogenous_GCN_Training/processed_data/Data/county_features_normalized.csv` - Normalized features
- `experiments/Homogenous_GCN_Training/processed_data/Data/county_features_normalization_metadata.json` - Transformation metadata
- `experiments/Homogenous_GCN_Training/processed_data/Models/county_graph.pt` - PyG graph object
- `experiments/Homogenous_GCN_Training/processed_data/Models/split_indices.pt` - Train/val/test splits

### Heterogeneous RGCN Pipeline (Full Reproduction)

To run the entire preprocessing pipeline for the heterogeneous RGCN model:

```bash
# ============================================
# Step 1: Download Raw Datasets (same as above)
# ============================================
python data/raw/download_datasets.py

# ============================================
# Step 2: Clean Individual Datasets
# ============================================
python data/raw/raw_to_clean_scripts/counties_master_clean.py
python data/raw/raw_to_clean_scripts/counties_eia_clean.py
python data/raw/raw_to_clean_scripts/datacenters_hetero_clean.py  # Note: different script
python data/raw/raw_to_clean_scripts/ffc_broadband_clean.py
python data/raw/raw_to_clean_scripts/ookla_clean.py
python data/raw/raw_to_clean_scripts/nri_hazard_clean.py
python data/raw/raw_to_clean_scripts/powerplants_hetero_clean.py  # Note: different script

# ============================================
# Step 3: Merge County Features
# (Outputs to experiments/Heterogeneous_RGCN_Training/processed_data/Data/unnormalized_features/county_features.csv)
# ============================================
python data/cleaned/hetero_cleaned_to_processed_scripts/merge_counties.py

# ============================================
# Step 4: Normalize Features (for each node type)
# ============================================
python data/cleaned/hetero_cleaned_to_processed_scripts/normalize_scripts/normalize_county_features.py
python data/cleaned/hetero_cleaned_to_processed_scripts/normalize_scripts/normalize_datacenter_features.py
python data/cleaned/hetero_cleaned_to_processed_scripts/normalize_scripts/normalize_powerplant_features.py

# ============================================
# Step 5: Build Heterogeneous Graph
# ============================================
python data/cleaned/hetero_cleaned_to_processed_scripts/build_edges.py
python data/cleaned/hetero_cleaned_to_processed_scripts/build_features.py
python data/cleaned/hetero_cleaned_to_processed_scripts/build_graph.py
```

**Expected Outputs:**
- Separate normalized feature files for counties, datacenters, and powerplants
- `experiments/Heterogeneous_RGCN_Training/processed_data/Models/hetero_graph.pt` - PyG HeteroData object
- `experiments/Heterogeneous_RGCN_Training/processed_data/Models/graph_edges.npz` - Edge lists
- `experiments/Heterogeneous_RGCN_Training/processed_data/Models/hetero_splits.pt` - Link prediction splits
- `experiments/Heterogeneous_RGCN_Training/processed_data/Models/node_mappings.json` - Node ID mappings

### Verification Steps

After running either pipeline, verify the outputs:

1. **Check file existence:**
   ```bash
   # Homogeneous
   ls experiments/Homogenous_GCN_Training/processed_data/Data/*.csv
   ls experiments/Homogenous_GCN_Training/processed_data/Models/*.pt
   
   # Heterogeneous
   ls experiments/Heterogeneous_RGCN_Training/processed_data/Data/normalized_features/*.csv
   ls experiments/Heterogeneous_RGCN_Training/processed_data/Models/*.pt
   ```

2. **Check data quality:**
   - Normalized CSVs should have no missing values
   - Graph objects should load without errors in PyTorch Geometric
   - Splits should cover all nodes/edges with no overlap

3. **Check normalization metadata:**
   - JSON files should contain StandardScaler parameters (mean, scale) for reproducibility
   - Feature column lists should match model expectations

## Data Pipeline Flow Summary

### High-Level Pipeline Overview

```
Raw Datasets (data/raw/datasets/)
    ↓ [Individual cleaning scripts]
Cleaned Datasets (data/cleaned/*.csv)
    ↓ [Merge script]
Merged Dataset (experiments/*/processed_data/Data/*.csv)
    ↓ [Normalization script]
Normalized Dataset (experiments/*/processed_data/Data/*_normalized.csv)
    ↓ [Graph construction script]
Graph Objects (experiments/*/processed_data/Models/*.pt)
```

### Merge Process Deep Dive

**Why Sequential Left Joins?**

The merge process uses sequential left joins to ensure:
1. **Complete county coverage:** Starting with `county_master` preserves all 3,144 US counties
2. **Handling missing data:** Counties without certain features (e.g., no powerplants) remain in the dataset
3. **Data quality:** Each join is independent, allowing missing value handling tailored to each data source
4. **Reproducibility:** The merge order is fixed and documented

**Merge Execution Flow:**

```python
# Step 1: Start with base dataset (all counties)
df_merged = county_master.copy()  # 3,144 counties

# Step 2: Create label from datacenters dataset
df_merged['label'] = df_merged['GEOID'].isin(datacenters['GEOID']).astype(int)

# Step 3: Sequential left joins (preserves all counties)
df_merged = df_merged.merge(eia[['GEOID', 'electricity_cost_cents_per_kwh']], 
                            on='GEOID', how='left')
df_merged = df_merged.merge(powerplants[['GEOID', 'total_capacity_mw', ...]], 
                            on='GEOID', how='left')
df_merged = df_merged.merge(fcc[['GEOID', 'Fiber_1000_100_cov', ...]], 
                            on='GEOID', how='left')
df_merged = df_merged.merge(ookla[['GEOID', 'Avg_download_mbps', ...]], 
                            on='GEOID', how='left')
df_merged = df_merged.merge(nri[['GEOID', 'risk_score', ...]], 
                            on='GEOID', how='left')

# Result: 3,144 rows (one per county) with potentially missing values
```

**After Merge: Missing Value Handling**

The merge process introduces missing values because:
- Not all counties have powerplants (~81% missing)
- Not all counties have Ookla speedtest data (~0.3% missing)
- Some counties may be missing from auxiliary datasets

The imputation strategy handles these systematically (see "Missing Value Imputation Strategy" section above).

**Key Design Decisions:**

1. **GEOID as Primary Key:** All merges use 5-digit FIPS code (GEOID) as the join key
   - Ensures consistency across all datasets
   - Handles leading zeros correctly (stored as string)

2. **Left Join Strategy:** Preserves all counties even if features are missing
   - Alternative (inner join) would exclude counties missing any feature
   - Missing values are handled post-merge with domain knowledge

3. **Label Created Early:** Binary label is created before merging datacenter data
   - Prevents including datacenter-specific columns in the merged dataset
   - Label is based solely on GEOID presence in datacenters dataset

## Data Quality Notes

- **GEOID Format**: All datasets use 5-digit FIPS codes (state + county) as the primary key
  - Stored as strings to preserve leading zeros (e.g., "01001" for Autauga County, AL)
  - Format: SSCCC where SS = state FIPS (2 digits), CCC = county FIPS (3 digits)
  
- **Missing Values**: Handled using domain-knowledge-based imputation (see merge script documentation)
  - All missing values are imputed before normalization
  - Final normalized datasets have zero missing values
  
- **Data Sources**: All datasets are from public sources:
  - **Census Bureau:** County master data, shapefiles
  - **eGRID (EPA):** Powerplant data
  - **FCC:** Broadband coverage data
  - **Ookla:** Internet performance data
  - **FEMA:** National Risk Index
  - **Various:** Datacenter locations, electricity costs
  
- **Temporal Coverage**: Most data is from 2020-2024, with some variation by source
  - County master: 2019-2020 demographics
  - Ookla: 2024 Q4 performance data
  - Powerplants: 2022 eGRID data
  
- **Spatial Coverage**: All US counties and territories (3,144 counties total)
  - Includes all 50 states + DC + territories
  - Some datasets may exclude very small territories
  
- **Reproducibility**: 
  - All transformation parameters are saved in normalization metadata JSON files
  - Merge scripts include detailed logging of imputation steps
  - Scripts are deterministic (no random operations)

## Troubleshooting

### Common Issues and Solutions

**Download failures:**
- **Symptom:** `download_datasets.py` fails to download files
- **Solution:** Check internet connection and Google Drive folder accessibility
- **Note:** Some datasets are large (>1GB); ensure sufficient disk space

**Missing dependencies:**
- **Symptom:** Import errors when running scripts
- **Solution:** Ensure all required packages are installed:
  ```bash
  pip install pandas numpy scikit-learn geopandas pyproj shapely fiona
  ```
- **Note:** For Ookla processing, `geopandas` and related spatial libraries are required

**Memory issues:**
- **Symptom:** Script crashes or hangs during Ookla processing
- **Solution:** 
  - Ookla processing can be memory-intensive (8GB+ RAM recommended)
  - Consider processing in chunks if memory is limited
  - Close other applications to free up RAM

**Shapefile errors:**
- **Symptom:** Errors loading county boundaries
- **Solution:** 
  - Verify `counties.zip` is properly extracted
  - Ensure shapefile directory structure is intact
  - Re-download if files appear corrupted

**Merge script errors:**
- **Symptom:** Missing columns or merge failures
- **Solution:**
  - Verify all cleaning scripts completed successfully
  - Check that all cleaned CSVs exist in `data/cleaned/`
  - Ensure GEOID column exists and is properly formatted in all datasets

**Normalization errors:**
- **Symptom:** StandardScaler fails or produces NaN values
- **Solution:**
  - Verify merged dataset has no missing values (check imputation step)
  - Ensure numeric columns contain valid numbers (not strings)
  - Check normalization metadata JSON for transformation parameters

**Graph construction errors:**
- **Symptom:** PyG graph object fails to load
- **Solution:**
  - Verify normalized feature files exist
  - Check that node count matches feature matrix dimensions
  - Ensure edge lists are properly formatted (source, target columns)

### Verification Checklist

Before proceeding to model training, verify:

- [ ] All cleaning scripts completed without errors
- [ ] All cleaned CSV files exist in `data/cleaned/`
- [ ] Merge script produced output file with expected row count (3,144 counties)
- [ ] Normalization metadata JSON contains StandardScaler parameters
- [ ] Normalized CSV has no missing values
- [ ] Graph objects load successfully in PyTorch Geometric
- [ ] Train/val/test splits are properly balanced
