"""
build_features.py

Extract and organize node features for heterogeneous graph.

Loads node mappings to ensure consistent ordering, extracts feature columns,
handles missing values, and saves feature matrices as .npy arrays.
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
EXPERIMENTS_DIR = BASE_DIR.parent.parent.parent / "experiments" / "Heterogeneous_RGCN_Training"
DATA_DIR = EXPERIMENTS_DIR / "processed_data" / "Data"
METADATA_DIR = DATA_DIR / "normalization_jsons"

# Input files
COUNTY_CSV = DATA_DIR / "county_features_normalized.csv"
DATACENTER_CSV = DATA_DIR / "datacenter_features_normalized.csv"
POWERPLANT_CSV = DATA_DIR / "powerplant_features_normalized.csv"
COUNTY_METADATA_JSON = METADATA_DIR / "county_features_normalization_metadata.json"
DATACENTER_METADATA_JSON = METADATA_DIR / "datacenter_features_normalization_metadata.json"
POWERPLANT_METADATA_JSON = METADATA_DIR / "powerplant_features_normalization_metadata.json"

# Output files
OUTPUT_DIR = EXPERIMENTS_DIR / "processed_data" / "Models" / "features"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
COUNTY_FEATURES_NPY = OUTPUT_DIR / "county_features.npy"
DATACENTER_FEATURES_NPY = OUTPUT_DIR / "datacenter_features.npy"
POWERPLANT_FEATURES_NPY = OUTPUT_DIR / "powerplant_features.npy"
FEATURE_METADATA_JSON = OUTPUT_DIR / "feature_metadata.json"

# Node mappings (created by build_edges.py)
MAPPINGS_JSON = EXPERIMENTS_DIR / "processed_data" / "Models" / "node_mappings.json"

# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def load_metadata(metadata_path: Path) -> dict:
    """Load normalization metadata JSON."""
    with open(metadata_path, "r") as f:
        return json.load(f)


def get_feature_columns(df: pd.DataFrame, metadata: dict) -> list:
    """Extract feature column names from metadata."""
    feature_columns = metadata.get("feature_columns", [])
    # Filter to only columns that exist in the dataframe
    feature_columns = [col for col in feature_columns if col in df.columns]
    return feature_columns


def get_id_columns(metadata: dict) -> list:
    """Extract ID column names from metadata."""
    return metadata.get("id_columns", [])


def check_missing_values(arr: np.ndarray, name: str) -> dict:
    """Check for NaN and Inf values in array."""
    nan_count = np.isnan(arr).sum()
    inf_count = np.isinf(arr).sum()
    
    # Convert numpy types to Python native types for JSON serialization
    stats = {
        "has_nan": bool(nan_count > 0),
        "nan_count": int(nan_count),
        "has_inf": bool(inf_count > 0),
        "inf_count": int(inf_count),
    }
    
    if nan_count > 0 or inf_count > 0:
        print(f"  ⚠️  {name}: Found {nan_count} NaN values, {inf_count} Inf values")
    else:
        print(f"  ✓ {name}: No NaN or Inf values")
    
    return stats


def create_feature_matrix(
    df: pd.DataFrame,
    id_column: str,
    id_to_idx: dict,
    feature_columns: list,
    node_type: str,
) -> tuple[np.ndarray, dict]:
    """
    Create feature matrix aligned to node ID mappings.
    
    Returns:
        feature_matrix: numpy array of shape [num_nodes, num_features]
        stats: dictionary with statistics about missing values
    """
    num_nodes = len(id_to_idx)
    num_features = len(feature_columns)
    
    # Initialize feature matrix with NaN (will help identify missing nodes)
    feature_matrix = np.full((num_nodes, num_features), np.nan, dtype=np.float32)
    
    # Map each row to its node index
    for _, row in df.iterrows():
        node_id = str(row[id_column])
        if node_id in id_to_idx:
            node_idx = id_to_idx[node_id]
            feature_values = row[feature_columns].values.astype(np.float32)
            feature_matrix[node_idx] = feature_values
    
    # Check for missing nodes (rows with all NaN)
    missing_nodes = np.isnan(feature_matrix).all(axis=1).sum()
    if missing_nodes > 0:
        print(f"  Warning: {missing_nodes} nodes have no features")
    
    # Check for missing values
    stats = check_missing_values(feature_matrix, node_type)
    
    return feature_matrix, stats


# ---------------------------------------------------------------------
# Load node mappings
# ---------------------------------------------------------------------
print("=" * 80)
print("Building Feature Matrices")
print("=" * 80)

print(f"\nLoading node mappings from: {MAPPINGS_JSON}")
with open(MAPPINGS_JSON, "r") as f:
    mappings = json.load(f)

county_id_to_idx = {k: int(v) for k, v in mappings["county"]["id_to_idx"].items()}
datacenter_id_to_idx = {k: int(v) for k, v in mappings["datacenter"]["id_to_idx"].items()}
powerplant_id_to_idx = {k: int(v) for k, v in mappings["powerplant"]["id_to_idx"].items()}

print(f"  Counties: {len(county_id_to_idx)} nodes")
print(f"  Datacenters: {len(datacenter_id_to_idx)} nodes")
print(f"  Powerplants: {len(powerplant_id_to_idx)} nodes")

# ---------------------------------------------------------------------
# Load CSVs and metadata
# ---------------------------------------------------------------------
print(f"\nLoading county data from: {COUNTY_CSV}")
counties_df = pd.read_csv(COUNTY_CSV, dtype={"GEOID": str})
counties_df["GEOID"] = counties_df["GEOID"].astype(str).str.zfill(5)
county_metadata = load_metadata(COUNTY_METADATA_JSON)
print(f"  Loaded {len(counties_df)} county records")

print(f"\nLoading datacenter data from: {DATACENTER_CSV}")
datacenters_df = pd.read_csv(DATACENTER_CSV, dtype={"GEOID": str, "datacenter_uid": str})
datacenters_df["GEOID"] = datacenters_df["GEOID"].astype(str).str.zfill(5)
datacenter_metadata = load_metadata(DATACENTER_METADATA_JSON)
print(f"  Loaded {len(datacenters_df)} datacenter records")

print(f"\nLoading powerplant data from: {POWERPLANT_CSV}")
powerplants_df = pd.read_csv(POWERPLANT_CSV, dtype={"GEOID": str, "oris_code": str})
powerplants_df["GEOID"] = powerplants_df["GEOID"].astype(str).str.zfill(5)
powerplants_df["oris_code"] = powerplants_df["oris_code"].astype(str)
powerplant_metadata = load_metadata(POWERPLANT_METADATA_JSON)
print(f"  Loaded {len(powerplants_df)} powerplant records")

# ---------------------------------------------------------------------
# Extract feature columns
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Extracting Feature Columns")
print("=" * 80)

county_feature_cols = get_feature_columns(counties_df, county_metadata)
datacenter_feature_cols = get_feature_columns(datacenters_df, datacenter_metadata)
powerplant_feature_cols = get_feature_columns(powerplants_df, powerplant_metadata)

print(f"\nCounty features: {len(county_feature_cols)} columns")
print(f"  Columns: {county_feature_cols[:5]}... (showing first 5)")

print(f"\nDatacenter features: {len(datacenter_feature_cols)} columns")
print(f"  Columns: {datacenter_feature_cols}")

print(f"\nPowerplant features: {len(powerplant_feature_cols)} columns")
print(f"  Columns: {powerplant_feature_cols[:5]}... (showing first 5)")

# ---------------------------------------------------------------------
# Create feature matrices
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Creating Feature Matrices")
print("=" * 80)

print("\n1. County features")
county_features, county_stats = create_feature_matrix(
    counties_df,
    id_column="GEOID",
    id_to_idx=county_id_to_idx,
    feature_columns=county_feature_cols,
    node_type="County",
)

print("\n2. Datacenter features")
datacenter_features, datacenter_stats = create_feature_matrix(
    datacenters_df,
    id_column="datacenter_uid",
    id_to_idx=datacenter_id_to_idx,
    feature_columns=datacenter_feature_cols,
    node_type="Datacenter",
)

print("\n3. Powerplant features")
powerplant_features, powerplant_stats = create_feature_matrix(
    powerplants_df,
    id_column="oris_code",
    id_to_idx=powerplant_id_to_idx,
    feature_columns=powerplant_feature_cols,
    node_type="Powerplant",
)

# ---------------------------------------------------------------------
# Save feature matrices
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Saving Feature Matrices")
print("=" * 80)

np.save(COUNTY_FEATURES_NPY, county_features)
print(f"\nSaved county features to: {COUNTY_FEATURES_NPY}")
print(f"  Shape: {county_features.shape}, dtype: {county_features.dtype}")

np.save(DATACENTER_FEATURES_NPY, datacenter_features)
print(f"\nSaved datacenter features to: {DATACENTER_FEATURES_NPY}")
print(f"  Shape: {datacenter_features.shape}, dtype: {datacenter_features.dtype}")

np.save(POWERPLANT_FEATURES_NPY, powerplant_features)
print(f"\nSaved powerplant features to: {POWERPLANT_FEATURES_NPY}")
print(f"  Shape: {powerplant_features.shape}, dtype: {powerplant_features.dtype}")

# ---------------------------------------------------------------------
# Save feature metadata
# ---------------------------------------------------------------------
feature_metadata = {
    "county": {
        "feature_columns": county_feature_cols,
        "shape": list(county_features.shape),
        "dtype": str(county_features.dtype),
        "missing_values": county_stats,
    },
    "datacenter": {
        "feature_columns": datacenter_feature_cols,
        "shape": list(datacenter_features.shape),
        "dtype": str(datacenter_features.dtype),
        "missing_values": datacenter_stats,
    },
    "powerplant": {
        "feature_columns": powerplant_feature_cols,
        "shape": list(powerplant_features.shape),
        "dtype": str(powerplant_features.dtype),
        "missing_values": powerplant_stats,
    },
}

with open(FEATURE_METADATA_JSON, "w") as f:
    json.dump(feature_metadata, f, indent=2)
print(f"\nSaved feature metadata to: {FEATURE_METADATA_JSON}")

# ---------------------------------------------------------------------
# Print summary
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Summary")
print("=" * 80)

print("\nFeature Matrix Shapes:")
print(f"  County:     {county_features.shape}")
print(f"  Datacenter: {datacenter_features.shape}")
print(f"  Powerplant: {powerplant_features.shape}")

print("\nMissing Value Statistics:")
print(f"  County:     NaN={county_stats['nan_count']}, Inf={county_stats['inf_count']}")
print(f"  Datacenter: NaN={datacenter_stats['nan_count']}, Inf={datacenter_stats['inf_count']}")
print(f"  Powerplant: NaN={powerplant_stats['nan_count']}, Inf={powerplant_stats['inf_count']}")

print("\n" + "=" * 80)
print("✅ Feature extraction complete!")
print("=" * 80)
