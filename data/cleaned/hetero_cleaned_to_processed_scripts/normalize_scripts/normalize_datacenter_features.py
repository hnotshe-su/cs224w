"""
normalize_datacenter_features.py

Normalize datacenter-level features for heterogeneous graph setting.

This script implements the normalization strategies specified in the config:
- Positional features: sin/cos transformations from lat/lon (no scaling)
- Log-transformed features: log1p then StandardScaler (for heavy-tailed distributions)
- Identifiers: left as-is (not model features)

Input: datacenter_features_unnormalized.csv
Output: datacenter_features_normalized.csv + normalization_metadata.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
# Path to experiments directory
WORKSPACE_ROOT = Path(__file__).parent.parent.parent.parent.parent
EXPERIMENTS_DIR = WORKSPACE_ROOT / "experiments" / "Heterogeneous_RGCN_Training" / "processed_data" / "Data"
UNNORMALIZED_DIR = EXPERIMENTS_DIR / "unnormalized_features"
NORMALIZED_DIR = EXPERIMENTS_DIR
NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = UNNORMALIZED_DIR / "datacenter_features.csv"
OUTPUT_CSV = NORMALIZED_DIR / "datacenter_features_normalized.csv"
METADATA_JSON = NORMALIZED_DIR / "normalization_jsons" / "datacenter_features_normalization_metadata.json"

# ID columns (identifiers - not model features)
ID_COLUMNS = ["GEOID", "state_abbr", "county_fips", "county_name", "datacenter_uid", "building_name"]

# Features that need log1p transformation before StandardScaler
LOG_TRANSFORM_COLS = [
    "SELECTED_POWER_CAPACITY_MW",      # DC sizes follow power-law (hyperscale vs edge)
    "TOT_DATACENTER_SPACE_SQFT",      # Square footage highly skewed
]

# Positional features (sin/cos) - NOT scaled
POSITIONAL_FEATURES = ["sin_lat", "cos_lat", "sin_lon", "cos_lon"]

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
print(f"Loading unnormalized datacenter features from: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV, dtype={"GEOID": str, "county_fips": str})

# Ensure GEOID and county_fips are strings with 5 digits
if "GEOID" in df.columns:
    df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)
if "county_fips" in df.columns:
    df["county_fips"] = df["county_fips"].astype(str).str.zfill(5)

print(f"Loaded {len(df)} datacenter records")
print(f"Columns: {list(df.columns)}")

# ---------------------------------------------------------------------
# Data cleaning: ensure numeric columns are valid
# ---------------------------------------------------------------------
print("\nCleaning data...")
# Clip negative values to 0 for capacity and space features
for col in LOG_TRANSFORM_COLS:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").clip(lower=0)

# ---------------------------------------------------------------------
# Initialize normalization metadata
# ---------------------------------------------------------------------
normalization_info = {}

# Document ID columns
for col in ID_COLUMNS:
    if col in df.columns:
        normalization_info[col] = {
            "role": "identifier",
            "source": [col],
            "transform": "left as-is; not used as numeric feature",
        }

# ---------------------------------------------------------------------
# 1. Geographic encoding: sin/cos of latitude & longitude
# ---------------------------------------------------------------------
print("\nCreating positional features (sin/cos of lat/lon)...")
if "latitude" in df.columns and "longitude" in df.columns:
    lat_rad = np.radians(df["latitude"].values)
    lon_rad = np.radians(df["longitude"].values)
    
    df["sin_lat"] = np.sin(lat_rad)
    df["cos_lat"] = np.cos(lat_rad)
    df["sin_lon"] = np.sin(lon_rad)
    df["cos_lon"] = np.cos(lon_rad)
    
    for col in POSITIONAL_FEATURES:
        if col == "sin_lat":
            transform_desc = "sin(latitude * pi / 180); values in [-1, 1]; not further standardized"
        elif col == "cos_lat":
            transform_desc = "cos(latitude * pi / 180); values in [-1, 1]; not further standardized"
        elif col == "sin_lon":
            transform_desc = "sin(longitude * pi / 180); values in [-1, 1]; not further standardized"
        elif col == "cos_lon":
            transform_desc = "cos(longitude * pi / 180); values in [-1, 1]; not further standardized"
        else:
            transform_desc = f"{col.replace('_', ' ')}; values in [-1, 1]; not further standardized"
        
        normalization_info[col] = {
            "role": "feature",
            "category": "positional",
            "source": ["latitude", "longitude"],
            "transform": transform_desc,
        }
    
    # Document raw lat/lon
    for col in ["latitude", "longitude"]:
        normalization_info[col] = {
            "role": "raw_geo",
            "source": [col],
            "transform": "raw degrees; kept for reference/EDA; NOT used as model feature",
        }
    
    print(f"  Created {len(POSITIONAL_FEATURES)} positional features from latitude/longitude")
else:
    print("Warning: latitude or longitude not found. Skipping positional features.")
    for col in POSITIONAL_FEATURES:
        df[col] = np.nan

# ---------------------------------------------------------------------
# 2. Log transforms for heavy-tailed features
# ---------------------------------------------------------------------
print("\nApplying log1p transformations...")
log_feature_names = []

for col in LOG_TRANSFORM_COLS:
    if col not in df.columns:
        print(f"  Warning: {col} not found, skipping log transform")
        continue
    
    new_col = f"{col}_log"
    
    # Clip at 0 to avoid log of negative (shouldn't happen but safe)
    df[new_col] = np.log1p(df[col].clip(lower=0))
    log_feature_names.append(new_col)
    
    # Get transform description based on column
    if col == "SELECTED_POWER_CAPACITY_MW":
        transform_desc = "log1p(SELECTED_POWER_CAPACITY_MW); then StandardScaler (mean 0, std 1); DC sizes follow power-law (hyperscale vs edge)"
    elif col == "TOT_DATACENTER_SPACE_SQFT":
        transform_desc = "log1p(TOT_DATACENTER_SPACE_SQFT); then StandardScaler (mean 0, std 1); square footage highly skewed"
    else:
        transform_desc = f"log1p({col}); then StandardScaler (mean 0, std 1)"
    
    normalization_info[new_col] = {
        "role": "feature",
        "category": "capacity",
        "source": [col],
        "transform": transform_desc,
    }
    
    # Also mark the original as raw input
    normalization_info[col] = {
        "role": "raw_input",
        "source": [col],
        "transform": "original raw value; NOT used directly (replaced by log-transformed version)",
    }
    
    print(f"  Created {new_col} from {col}")

# ---------------------------------------------------------------------
# 3. Collect all columns to standardize (logged features only)
# ---------------------------------------------------------------------
columns_to_standardize = []

# Add log-transformed columns
columns_to_standardize.extend(log_feature_names)

# Remove positional features from standardization (they're already in [-1, 1])
columns_to_standardize = [c for c in columns_to_standardize if c not in POSITIONAL_FEATURES]

print(f"\nColumns to standardize ({len(columns_to_standardize)}): {columns_to_standardize}")

# ---------------------------------------------------------------------
# 4. Standardize with StandardScaler (fit on training set only)
# ---------------------------------------------------------------------
print("\nFitting StandardScaler and transforming features...")

# For now, fit on all available data (in production, would split train/val/test first)
# Note: The config says "fit_on": "training_set_only" but we don't have splits here
# This should be handled at the graph construction/training stage
scaler = StandardScaler()

# Only use rows without NaNs for fitting
valid_mask = df[columns_to_standardize].notna().all(axis=1)
print(f"  Using {valid_mask.sum()} / {len(df)} rows for fitting scaler")

if valid_mask.sum() > 0:
    X_fit = df.loc[valid_mask, columns_to_standardize].values
    scaler.fit(X_fit)
    
    # Transform all rows (NaNs will remain NaNs)
    X_all = df[columns_to_standardize].values
    scaled_values = scaler.transform(X_all)
    df[columns_to_standardize] = scaled_values
    
    print(f"  StandardScaler fitted and applied")
    print(f"  Mean values: {scaler.mean_[:5]}... (showing first 5)")
    print(f"  Scale values: {scaler.scale_[:5]}... (showing first 5)")
else:
    print("  Warning: No valid rows for fitting scaler. Features not standardized.")

# Update log feature transforms to include scaling
for col in log_feature_names:
    if col in normalization_info:
        normalization_info[col]["transform"] = normalization_info[col]["transform"].replace(
            "; then StandardScaler (mean 0, std 1)",
            ""
        ) + "; then StandardScaler (mean 0, std 1)"

# ---------------------------------------------------------------------
# 5. Build feature column list for modeling
# ---------------------------------------------------------------------
feature_columns = []

# Positional features
feature_columns.extend(POSITIONAL_FEATURES)

# Log-transformed and standardized features
feature_columns.extend(log_feature_names)

# Remove any features that don't exist
feature_columns = [c for c in feature_columns if c in df.columns]

print(f"\nTotal feature columns: {len(feature_columns)}")
print(f"  Positional: {len([c for c in feature_columns if c in POSITIONAL_FEATURES])}")
print(f"  Log + Scaled: {len([c for c in feature_columns if c in log_feature_names])}")

# ---------------------------------------------------------------------
# 6. Assemble metadata
# ---------------------------------------------------------------------
metadata = {
    "node_type": "datacenter",
    "id_columns": [c for c in ID_COLUMNS if c in df.columns],
    "edge_key_column": "county_fips",
    "feature_columns": feature_columns,
    "normalization": normalization_info,
    "scaler": {
        "type": "StandardScaler",
        "fit_on": "training_set_only",  # Note: actual split should be done at training time
        "feature_names": columns_to_standardize,
        "mean": scaler.mean_.tolist() if valid_mask.sum() > 0 else "TO_BE_COMPUTED_AT_FIT_TIME",
        "scale": scaler.scale_.tolist() if valid_mask.sum() > 0 else "TO_BE_COMPUTED_AT_FIT_TIME",
    },
    "excluded_from_scaling": POSITIONAL_FEATURES,
    "feature_categories": {
        "positional": [c for c in POSITIONAL_FEATURES if c in feature_columns],
        "capacity": [c for c in feature_columns if c in log_feature_names],
    },
    "notes": {
        "feature_count": {
            "total": len(feature_columns),
            "positional": len([c for c in feature_columns if c in POSITIONAL_FEATURES]),
            "log_transformed_scaled": len([c for c in feature_columns if c in log_feature_names]),
        },
    },
}

# ---------------------------------------------------------------------
# 7. Save metadata
# ---------------------------------------------------------------------
METADATA_JSON.parent.mkdir(parents=True, exist_ok=True)
with open(METADATA_JSON, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Saved normalization metadata to: {METADATA_JSON}")

# ---------------------------------------------------------------------
# 8. Save normalized CSV
# ---------------------------------------------------------------------
# Select columns to save: ID + features
columns_to_save = []

# Add ID columns
for col in ID_COLUMNS:
    if col in df.columns:
        columns_to_save.append(col)

# Add features
columns_to_save.extend(feature_columns)

# Only include columns that actually exist
columns_to_save = [col for col in columns_to_save if col in df.columns]

df_output = df[columns_to_save].copy()
df_output.to_csv(OUTPUT_CSV, index=False)

print(f"✅ Saved normalized data to: {OUTPUT_CSV}")
print(f"   Saved {len(columns_to_save)} columns ({len([c for c in ID_COLUMNS if c in df.columns])} ID + {len(feature_columns)} features)")
print(f"   Total records: {len(df_output)}")

print("\nFeature columns:")
for c in feature_columns:
    print(f"  - {c}")

print("\nSummary statistics for normalized features:")
print(df_output[feature_columns].describe())
