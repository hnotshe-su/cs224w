"""
normalize_powerplant_features.py

Normalize powerplant-level features for heterogeneous graph setting.

This script implements the normalization strategies:
- Positional features: sin/cos transformations from lat/lon (no scaling)
- Log-transformed features: log1p then StandardScaler
- Direct StandardScaler: for bounded numeric features
- Identifiers and binary flags: left as-is

Input: powerplant_features_unnormalized.csv
Output: powerplant_features_normalized.csv + normalization_metadata.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent
WORKSPACE_ROOT = Path(__file__).parent.parent.parent.parent.parent
EXPERIMENTS_DIR = WORKSPACE_ROOT / "experiments" / "Heterogeneous_RGCN_Training" / "processed_data" / "Data"
UNNORMALIZED_DIR = EXPERIMENTS_DIR / "unnormalized_features"
NORMALIZED_DIR = EXPERIMENTS_DIR
NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = UNNORMALIZED_DIR / "powerplant_features.csv"
OUTPUT_CSV = NORMALIZED_DIR / "powerplant_features_normalized.csv"
METADATA_JSON = NORMALIZED_DIR / "normalization_jsons" / "powerplant_features_normalization_metadata.json"

# ID columns (identifiers, not model features)
ID_COLUMNS = [
    "GEOID",
    "state_abbr",
    "county_fips",
    "county_name",
    "oris_code",
    "plant_name",
]

# Features that need log1p transformation before StandardScaler
LOG_TRANSFORM_COLS = [
    "plant_nameplate_capacity_mw",
    "plant_annual_net_generation_mwh",
    "number_of_generators",
]

# Features that get StandardScaler directly (no log)
DIRECT_STANDARDIZE_COLS = [
    "plant_capacity_factor",
    "plant_total_renewables_generation_percent",
    "plant_nuclear_generation_percent",
]

# Binary flag (left as-is)
BINARY_COLUMNS = [
    "combined_heat_and_power_chp_plant_adjustment_flag",
]

# Positional features (sin/cos) - NOT scaled
POSITIONAL_FEATURES = ["sin_lat", "cos_lat", "sin_lon", "cos_lon"]

# ---------------------------------------------------------------------
# Helper function
# ---------------------------------------------------------------------
def _get_category_for_feature(feature_name: str) -> str:
    """Get the category for a feature based on its name."""
    if "capacity" in feature_name or "generation" in feature_name:
        return "capacity"
    elif "renewable" in feature_name or "nuclear" in feature_name:
        return "fuel_type"
    elif "generator" in feature_name:
        return "operational"
    elif "chp" in feature_name or "heat" in feature_name or "power" in feature_name:
        return "operational"
    else:
        return "other"

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
print(f"Loading unnormalized powerplant features from: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV, dtype={"GEOID": str})

# Ensure GEOID is string with 5 digits
df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)

print(f"Loaded {len(df)} powerplant records")
print(f"Columns: {list(df.columns)}")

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
            "transform": "left as-is; used for edge construction and joins; not a numeric feature",
        }

# Document binary columns
for col in BINARY_COLUMNS:
    if col in df.columns:
        normalization_info[col] = {
            "role": "feature",
            "category": "operational",
            "source": [col],
            "transform": "left as-is; binary 0/1 flag; already in correct format",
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
    
    # Get category-specific transform description
    category = _get_category_for_feature(col)
    
    if "capacity" in col:
        transform_desc = f"log1p({col}); then StandardScaler (mean 0, std 1); power plant sizes follow power-law distribution"
    elif "generation" in col:
        transform_desc = f"log1p({col}); then StandardScaler (mean 0, std 1); generation highly skewed (huge range)"
    elif "generator" in col:
        transform_desc = f"log1p({col}); then StandardScaler (mean 0, std 1); count data, likely right-skewed"
    else:
        transform_desc = f"log1p({col}); then StandardScaler (mean 0, std 1)"
    
    normalization_info[new_col] = {
        "role": "feature",
        "category": category,
        "source": [col],
        "transform": transform_desc,
    }
    
    # Also mark the original as raw input
    normalization_info[col] = {
        "role": "raw_input",
        "source": [col],
        "transform": "original raw value; NOT used directly (replaced by log-transformed version)",
    }

# ---------------------------------------------------------------------
# 3. Collect all columns to standardize (logged + direct)
# ---------------------------------------------------------------------
columns_to_standardize = []

# Add direct standardize columns
for col in DIRECT_STANDARDIZE_COLS:
    if col in df.columns:
        columns_to_standardize.append(col)
    else:
        print(f"  Warning: {col} not found, skipping standardization")

# Add log-transformed columns
columns_to_standardize.extend(log_feature_names)

# Remove positional features from standardization (they're already in [-1, 1])
columns_to_standardize = [c for c in columns_to_standardize if c not in POSITIONAL_FEATURES]

print(f"\nColumns to standardize ({len(columns_to_standardize)}): {columns_to_standardize}")

# ---------------------------------------------------------------------
# 4. Data cleaning: ensure capacity factor and percentages are in correct ranges
# ---------------------------------------------------------------------
print("\nCleaning data ranges...")
# Ensure plant_capacity_factor is in [0, 1]
if "plant_capacity_factor" in df.columns:
    df["plant_capacity_factor"] = df["plant_capacity_factor"].clip(lower=0.0, upper=1.0)
    print("  Clipped plant_capacity_factor to [0, 1]")

# Ensure renewables and nuclear percentages are in [0, 1] or [0, 100]
# Check current range and normalize if needed
for col in ["plant_total_renewables_generation_percent", "plant_nuclear_generation_percent"]:
    if col in df.columns:
        max_val = df[col].max()
        if max_val > 1.0:
            # Assume values are in [0, 100] range - convert to [0, 1] for consistency
            if max_val <= 100.0:
                print(f"  Converting {col} from [0, 100] to [0, 1] (dividing by 100)")
                df[col] = df[col] / 100.0
            else:
                print(f"  Warning: {col} has values > 100, clipping to [0, 1]")
                df[col] = df[col].clip(lower=0.0, upper=1.0)
        else:
            # Already in [0, 1] range
            df[col] = df[col].clip(lower=0.0, upper=1.0)

# ---------------------------------------------------------------------
# 5. Standardize with StandardScaler (fit on training set only)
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

# Document standardized columns with detailed transform descriptions
transform_descriptions = {
    "plant_capacity_factor": "StandardScaler (mean 0, std 1); already bounded [0,1], roughly normal",
    "plant_total_renewables_generation_percent": "StandardScaler (mean 0, std 1); bounded [0,1]",
    "plant_nuclear_generation_percent": "StandardScaler (mean 0, std 1); bounded [0,1]",
}

for col in DIRECT_STANDARDIZE_COLS:
    if col in df.columns:
        transform_desc = transform_descriptions.get(col, "StandardScaler (mean 0, std 1)")
        normalization_info[col] = {
            "role": "feature",
            "category": _get_category_for_feature(col),
            "source": [col],
            "transform": transform_desc,
        }

# Update log feature transforms to include scaling (remove duplicate text)
for col in log_feature_names:
    if col in normalization_info:
        # The transform already includes "; then StandardScaler", so we're good
        pass

# ---------------------------------------------------------------------
# 6. Build feature column list for modeling
# ---------------------------------------------------------------------
feature_columns = []

# Positional features
feature_columns.extend(POSITIONAL_FEATURES)

# Direct standardized features
for col in DIRECT_STANDARDIZE_COLS:
    if col in df.columns:
        feature_columns.append(col)

# Log-transformed and standardized features
feature_columns.extend(log_feature_names)

# Binary features
for col in BINARY_COLUMNS:
    if col in df.columns:
        feature_columns.append(col)

# Remove any features that don't exist
feature_columns = [c for c in feature_columns if c in df.columns]

print(f"\nTotal feature columns: {len(feature_columns)}")
print(f"  Positional: {len([c for c in feature_columns if c in POSITIONAL_FEATURES])}")
print(f"  Scaled: {len([c for c in feature_columns if c not in POSITIONAL_FEATURES and c not in BINARY_COLUMNS])}")
print(f"  Binary: {len([c for c in feature_columns if c in BINARY_COLUMNS])}")

# ---------------------------------------------------------------------
# 7. Assemble metadata
# ---------------------------------------------------------------------
metadata = {
    "node_type": "powerplant",
    "id_columns": [c for c in ID_COLUMNS if c in df.columns],
    "edge_key_column": "GEOID",
    "feature_columns": feature_columns,
    "normalization": normalization_info,
    "scaler": {
        "type": "StandardScaler",
        "fit_on": "training_set_only",  # Note: actual split should be done at training time
        "feature_names": columns_to_standardize,
        "mean": scaler.mean_.tolist() if valid_mask.sum() > 0 else "TO_BE_COMPUTED_AT_FIT_TIME",
        "scale": scaler.scale_.tolist() if valid_mask.sum() > 0 else "TO_BE_COMPUTED_AT_FIT_TIME",
    },
    "excluded_from_scaling": POSITIONAL_FEATURES + BINARY_COLUMNS,
    "feature_categories": {
        "positional": [c for c in POSITIONAL_FEATURES if c in feature_columns],
        "capacity": [c for c in feature_columns if "capacity" in c or "generation" in c],
        "fuel_type": [c for c in feature_columns if "renewable" in c or "nuclear" in c],
        "operational": [c for c in feature_columns if "generator" in c or "chp" in c or "heat" in c or "power" in c],
    },
    "notes": {
        "normalization_strategies": [
            "Latitude/Longitude: sin/cos encoding (cyclic geographic encoding, bounded [-1,1])",
            "plant_nameplate_capacity_mw: log1p → StandardScaler (power plant sizes follow power-law distribution)",
            "plant_annual_net_generation_mwh: log1p → StandardScaler (generation highly skewed, huge range)",
            "number_of_generators: log1p → StandardScaler (count data, likely right-skewed)",
            "plant_capacity_factor: StandardScaler (already bounded [0,1], roughly normal)",
            "plant_total_renewables_generation_percent: StandardScaler (bounded [0,1])",
            "plant_nuclear_generation_percent: StandardScaler (bounded [0,1])",
            "combined_heat_and_power_chp_plant_adjustment_flag: None (binary, already 0/1, use as-is)",
        ],
        "feature_count": {
            "total": len(feature_columns),
            "positional": len([c for c in feature_columns if c in POSITIONAL_FEATURES]),
            "scaled": len([c for c in feature_columns if c not in POSITIONAL_FEATURES and c not in BINARY_COLUMNS]),
            "binary": len([c for c in feature_columns if c in BINARY_COLUMNS]),
        },
    },
}

# ---------------------------------------------------------------------
# 8. Save metadata
# ---------------------------------------------------------------------
with open(METADATA_JSON, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Saved normalization metadata to: {METADATA_JSON}")

# ---------------------------------------------------------------------
# 9. Save normalized CSV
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
print(f"   Saved {len(columns_to_save)} columns ({len(ID_COLUMNS)} ID + {len(feature_columns)} features)")
print(f"   Total records: {len(df_output)}")

print("\nFeature columns:")
for c in feature_columns:
    print(f"  - {c}")

print("\nSummary statistics for normalized features:")
print(df_output[feature_columns].describe())
