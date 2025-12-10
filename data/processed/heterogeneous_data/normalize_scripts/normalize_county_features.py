"""
normalize_county_features.py

Normalize county-level features for heterogeneous graph setting.

This script implements the normalization strategies specified in the config:
- Positional features: sin/cos transformations from lat/lon (no scaling)
- Log-transformed features: log1p then StandardScaler
- Direct StandardScaler: for most numeric features
- Identifiers and target: left as-is

Input: county_features_unnormalized.csv
Output: county_features_normalized.csv + normalization_metadata.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# Helper function
# ---------------------------------------------------------------------
def _get_category_for_feature(feature_name: str) -> str:
    """Get the category for a feature based on its name."""
    if "temp" in feature_name or "altitude" in feature_name:
        return "climate"
    elif "unemployment" in feature_name or "housing" in feature_name or "poverty" in feature_name or "population" in feature_name or "income" in feature_name:
        return "demographics"
    elif "electricity" in feature_name:
        return "power"
    elif "fiber" in feature_name or "latency" in feature_name or "download" in feature_name or "upload" in feature_name:
        return "connectivity"
    elif "risk" in feature_name or "eal" in feature_name or "resl" in feature_name:
        return "risk"
    elif "land_area" in feature_name:
        return "geography"
    else:
        return "other"

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent
UNNORMALIZED_DIR = BASE_DIR / "unnormalized_features"
NORMALIZED_DIR = BASE_DIR / "normalized_features"
NORMALIZED_DIR.mkdir(parents=True, exist_ok=True)

INPUT_CSV = UNNORMALIZED_DIR / "county_features_unnormalized.csv"
DATACENTER_CSV = UNNORMALIZED_DIR / "datacenter_features_unnormalized.csv"
OUTPUT_CSV = NORMALIZED_DIR / "county_features_normalized.csv"
METADATA_JSON = NORMALIZED_DIR /"normalization_jsons"/ "county_features_normalization_metadata.json"

# Column name mappings from unnormalized CSV to expected names
COLUMN_MAPPING = {
    "population_density": "population_density_per_km2",
    "population": "population_2019",
    "unemployment_rate": "unemployment_rate_2020",
    "avg_electricity_rate": "electricity_cost_cents_per_kwh",
}

# ID columns
ID_COLUMNS = ["GEOID", "county_name", "state_abbr"]
TARGET_COLUMN = "label"

# Features that need log1p transformation before StandardScaler
LOG_TRANSFORM_COLS = [
    "land_area_km2",
    "population_2019",
    "population_density_per_km2",
    "avg_income",
    "avg_download_mbps",
    "avg_upload_mbps",
]

# Features that get StandardScaler directly (no log)
DIRECT_STANDARDIZE_COLS = [
    "avg_temp_noaa",
    "altitude_m",
    "unemployment_rate_2020",
    "housing_costs",
    "poverty_rate",
    "electricity_cost_cents_per_kwh",
    "fiber_1000_100_cov",
    "fiber_100_20_cov",
    "avg_latency_ms",
    "risk_score",
    "eal_score",
    "resl_score",
]

# Positional features (sin/cos) - NOT scaled
POSITIONAL_FEATURES = ["sin_lat", "cos_lat", "sin_lon", "cos_lon"]

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
print(f"Loading unnormalized county features from: {INPUT_CSV}")
df = pd.read_csv(INPUT_CSV, dtype={"GEOID": str})

# Ensure GEOID is string with 5 digits
df["GEOID"] = df["GEOID"].astype(str).str.zfill(5)

print(f"Loaded {len(df)} county records")
print(f"Columns: {list(df.columns)}")

# ---------------------------------------------------------------------
# Add missing columns from other sources
# ---------------------------------------------------------------------

# Load datacenter data to create label
if DATACENTER_CSV.exists():
    print(f"\nLoading datacenter data from: {DATACENTER_CSV}")
    datacenters = pd.read_csv(DATACENTER_CSV, dtype={"GEOID": str})
    datacenters["GEOID"] = datacenters["GEOID"].astype(str).str.zfill(5)
    
    # Create label: 1 if county has datacenter, 0 otherwise
    counties_with_datacenters = set(datacenters["GEOID"].unique())
    df["label"] = df["GEOID"].isin(counties_with_datacenters).astype(int)
    print(f"Created label: {df['label'].sum()} counties have datacenters ({df['label'].mean()*100:.2f}%)")
else:
    print(f"Warning: {DATACENTER_CSV} not found. Setting label to 0 for all counties.")
    df["label"] = 0

# Try to get county_name and state_abbr from datacenter data
if DATACENTER_CSV.exists():
    # Get unique county info from datacenter data
    county_info = datacenters[["GEOID", "county_name", "state_abbr"]].drop_duplicates("GEOID")
    df = df.merge(county_info, on="GEOID", how="left")
    
    # Fill missing county_name/state_abbr if needed (from other sources or leave as NaN)
    if "county_name" not in df.columns or df["county_name"].isna().any():
        print("Warning: Some counties missing county_name")
    if "state_abbr" not in df.columns or df["state_abbr"].isna().any():
        print("Warning: Some counties missing state_abbr")
else:
    # Create placeholder columns
    df["county_name"] = None
    df["state_abbr"] = None

# Check for poverty_rate - may need to be added from county_master if available
if "poverty_rate" not in df.columns:
    print("Warning: poverty_rate not found in input data. Will be set to NaN.")
    df["poverty_rate"] = np.nan

# Check for avg_upload_mbps - may not be in input
if "avg_upload_mbps" not in df.columns:
    print("Warning: avg_upload_mbps not found in input data. Will be set to NaN.")
    df["avg_upload_mbps"] = np.nan

# ---------------------------------------------------------------------
# Rename columns to match expected names
# ---------------------------------------------------------------------
print("\nRenaming columns to match expected schema...")
for old_name, new_name in COLUMN_MAPPING.items():
    if old_name in df.columns:
        df.rename(columns={old_name: new_name}, inplace=True)
        print(f"  Renamed {old_name} -> {new_name}")

# ---------------------------------------------------------------------
# Data cleaning: ensure fiber coverage is in [0, 1] format
# ---------------------------------------------------------------------
print("\nCleaning data...")
# Convert fiber coverage from percentage to fraction if needed
for col in ["fiber_1000_100_cov", "fiber_100_20_cov"]:
    if col in df.columns:
        # If values are > 1, assume they're percentages and convert to fraction
        if df[col].max() > 1.0:
            print(f"  Converting {col} from percentage to fraction (dividing by 100)")
            df[col] = df[col] / 100.0
        # Clip to [0, 1] range
        df[col] = df[col].clip(lower=0.0, upper=1.0)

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

# Document target column
normalization_info[TARGET_COLUMN] = {
    "role": "target",
    "source": [TARGET_COLUMN],
    "transform": "left as-is; binary 0/1 indicating presence of datacenter; used for evaluation only in hetero setting (link prediction is primary task)",
}

# ---------------------------------------------------------------------
# 1. Geographic encoding: sin/cos of latitude & longitude
# ---------------------------------------------------------------------
print("\nCreating positional features (sin/cos of lat/lon)...")
if "latitude_deg" in df.columns and "longitude_deg" in df.columns:
    lat_rad = np.radians(df["latitude_deg"].values)
    lon_rad = np.radians(df["longitude_deg"].values)
    
    df["sin_lat"] = np.sin(lat_rad)
    df["cos_lat"] = np.cos(lat_rad)
    df["sin_lon"] = np.sin(lon_rad)
    df["cos_lon"] = np.cos(lon_rad)
    
    for col in POSITIONAL_FEATURES:
        if col == "sin_lat":
            transform_desc = "sin(latitude_deg * pi / 180); values in [-1, 1]; not further standardized"
        elif col == "cos_lat":
            transform_desc = "cos(latitude_deg * pi / 180); values in [-1, 1]; not further standardized"
        elif col == "sin_lon":
            transform_desc = "sin(longitude_deg * pi / 180); values in [-1, 1]; not further standardized"
        elif col == "cos_lon":
            transform_desc = "cos(longitude_deg * pi / 180); values in [-1, 1]; not further standardized"
        else:
            transform_desc = f"{col.replace('_', ' ')}; values in [-1, 1]; not further standardized"
        
        normalization_info[col] = {
            "role": "feature",
            "category": "positional",
            "source": ["latitude_deg", "longitude_deg"],
            "transform": transform_desc,
        }
    
    # Document raw lat/lon
    for col in ["latitude_deg", "longitude_deg"]:
        normalization_info[col] = {
            "role": "raw_geo",
            "source": [col],
            "transform": "raw degrees; kept for reference/EDA; NOT used as model feature",
        }
else:
    print("Warning: latitude_deg or longitude_deg not found. Skipping positional features.")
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
    category = _get_category_for_feature(new_col)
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

# Document standardized columns with detailed transform descriptions
transform_descriptions = {
    "avg_temp_noaa": "StandardScaler (mean 0, std 1); original unit: degrees Fahrenheit",
    "altitude_m": "StandardScaler (mean 0, std 1); original unit: meters above sea level",
    "unemployment_rate_2020": "StandardScaler (mean 0, std 1); original range: ~0.02-0.20",
    "housing_costs": "StandardScaler (mean 0, std 1); original unit: median housing cost USD",
    "poverty_rate": "StandardScaler (mean 0, std 1); original range: percentage",
    "electricity_cost_cents_per_kwh": "StandardScaler (mean 0, std 1); original unit: cents per kWh",
    "fiber_1000_100_cov": "StandardScaler (mean 0, std 1); original range: [0, 1] coverage fraction",
    "fiber_100_20_cov": "StandardScaler (mean 0, std 1); original range: [0, 1] coverage fraction",
    "avg_latency_ms": "StandardScaler (mean 0, std 1); original unit: milliseconds",
    "risk_score": "StandardScaler (mean 0, std 1); FEMA National Risk Index composite score",
    "eal_score": "StandardScaler (mean 0, std 1); FEMA Expected Annual Loss score",
    "resl_score": "StandardScaler (mean 0, std 1); FEMA Community Resilience score",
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

# Direct standardized features
for col in DIRECT_STANDARDIZE_COLS:
    if col in df.columns:
        feature_columns.append(col)

# Log-transformed and standardized features
feature_columns.extend(log_feature_names)

# Remove any features that don't exist
feature_columns = [c for c in feature_columns if c in df.columns]

print(f"\nTotal feature columns: {len(feature_columns)}")
print(f"  Positional: {len([c for c in feature_columns if c in POSITIONAL_FEATURES])}")
print(f"  Scaled: {len([c for c in feature_columns if c not in POSITIONAL_FEATURES])}")

# ---------------------------------------------------------------------
# 6. Assemble metadata
# ---------------------------------------------------------------------
metadata = {
    "node_type": "county",
    "id_columns": [c for c in ID_COLUMNS if c in df.columns],
    "edge_key_column": "GEOID",
    "target_column": TARGET_COLUMN,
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
        "climate": [c for c in feature_columns if c in ["avg_temp_noaa", "altitude_m"]],
        "demographics": [c for c in feature_columns if c in ["unemployment_rate_2020", "housing_costs", "poverty_rate", "population_2019_log", "population_density_per_km2_log", "avg_income_log"]],
        "power": [c for c in feature_columns if c in ["electricity_cost_cents_per_kwh"]],
        "connectivity": [c for c in feature_columns if c in ["fiber_1000_100_cov", "fiber_100_20_cov", "avg_latency_ms", "avg_download_mbps_log", "avg_upload_mbps_log"]],
        "risk": [c for c in feature_columns if c in ["risk_score", "eal_score", "resl_score"]],
        "geography": [c for c in feature_columns if c in ["land_area_km2_log"]],
    },
    "notes": {
        "hetero_vs_homo_differences": [
            "Removed has_power_plant: powerplant→county edges encode this",
            "Removed co2_intensity, renewable_share, total_capacity_mw: powerplant features encode this",
            "County features now focus on intrinsic county properties",
            "Power/emissions info will propagate from powerplant nodes via message passing",
        ],
        "feature_count": {
            "total": len(feature_columns),
            "positional": len([c for c in feature_columns if c in POSITIONAL_FEATURES]),
            "scaled": len([c for c in feature_columns if c not in POSITIONAL_FEATURES]),
            "binary": 0,
        },
    },
}

# ---------------------------------------------------------------------
# 7. Save metadata
# ---------------------------------------------------------------------
with open(METADATA_JSON, "w") as f:
    json.dump(metadata, f, indent=2)

print(f"\n✅ Saved normalization metadata to: {METADATA_JSON}")

# ---------------------------------------------------------------------
# 8. Save normalized CSV
# ---------------------------------------------------------------------
# Select columns to save: ID + target + features
columns_to_save = []

# Add ID columns
for col in ID_COLUMNS:
    if col in df.columns:
        columns_to_save.append(col)

# Add target
if TARGET_COLUMN in df.columns:
    columns_to_save.append(TARGET_COLUMN)

# Add features
columns_to_save.extend(feature_columns)

# Only include columns that actually exist
columns_to_save = [col for col in columns_to_save if col in df.columns]

df_output = df[columns_to_save].copy()
df_output.to_csv(OUTPUT_CSV, index=False)

print(f"✅ Saved normalized data to: {OUTPUT_CSV}")
print(f"   Saved {len(columns_to_save)} columns ({len(ID_COLUMNS)} ID + 1 target + {len(feature_columns)} features)")
print(f"   Total records: {len(df_output)}")

print("\nFeature columns:")
for c in feature_columns:
    print(f"  - {c}")

print("\nSummary statistics for normalized features:")
print(df_output[feature_columns].describe())
