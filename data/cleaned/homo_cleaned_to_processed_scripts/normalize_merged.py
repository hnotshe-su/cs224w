"""
normalize_counties.py

Normalize county-level features for CS224W datacenter placement project.

Input schema (raw CSV):
    county_fips, county_name, state_abbr, label,
    latitude_deg, longitude_deg,
    land_area_km2,
    population_2019,
    population_density_per_km2,
    avg_temp_noaa,
    altitude_m,
    avg_income,
    unemployment_rate_2020,
    housing_costs,
    poverty_rate,
    total_capacity_mw,
    co2_intensity_lb_per_mwh,
    renewable_share,
    electricity_cost_cents_per_kwh,
    fiber_1000_100_cov,
    fiber_100_20_cov,
    avg_download_mbps,
    avg_upload_mbps,
    avg_latency_ms,
    risk_score,
    eal_score,
    resl_score

Output:
    - counties_normalized.csv
    - normalization_metadata.json (documents how each column was normalized)
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import StandardScaler

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
# Define paths
BASE_DIR = Path(__file__).parent
PROCESSED_DIR = BASE_DIR.parent.parent.parent / "experiments" / "Homogenous_GCN_Training" / "processed_data"/"Data"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists

INPUT_CSV = PROCESSED_DIR / "county_features.csv"  # Input from merge script
OUTPUT_CSV = PROCESSED_DIR / "county_features_normalized.csv"
METADATA_JSON = PROCESSED_DIR / "county_features_normalization_metadata.json"

ID_COLUMNS = ["GEOID", "county_name", "state_abbr"]
TARGET_COLUMN = "label"

# Columns we will log-transform THEN standardize
LOG_TRANSFORM_COLS = [
    "land_area_km2",
    "population_2019",
    "population_density_per_km2",
    "avg_income",
    "total_capacity_mw",
    "avg_download_mbps",
    "avg_upload_mbps",
]

# Columns we will standardize directly (no log)
DIRECT_STANDARDIZE_COLS = [
    "avg_temp_noaa",
    "altitude_m",
    "unemployment_rate_2020",
    "housing_costs",
    "poverty_rate",
    "co2_intensity_lb_per_mwh",
    "renewable_share",
    "electricity_cost_cents_per_kwh",
    "fiber_1000_100_cov",
    "fiber_100_20_cov",
    "avg_latency_ms",
    "risk_score",
    "eal_score",
    "resl_score",
]

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
df = pd.read_csv(INPUT_CSV, dtype={"county_fips": str})

normalization_info = {}

# Document ID + target columns
for col in ID_COLUMNS:
    normalization_info[col] = {
        "role": "identifier",
        "source": [col],
        "transform": "left as-is; not used as numeric feature for the model",
    }

normalization_info[TARGET_COLUMN] = {
    "role": "target",
    "source": [TARGET_COLUMN],
    "transform": "left as-is; not normalized (supervision label)",
}

# ---------------------------------------------------------------------
# 1. Geographic encoding: sin/cos of latitude & longitude
# ---------------------------------------------------------------------
lat_rad = np.radians(df["latitude_deg"].values)
lon_rad = np.radians(df["longitude_deg"].values)

df["sin_lat"] = np.sin(lat_rad)
df["cos_lat"] = np.cos(lat_rad)
df["sin_lon"] = np.sin(lon_rad)
df["cos_lon"] = np.cos(lon_rad)

for col in ["sin_lat", "cos_lat", "sin_lon", "cos_lon"]:
    normalization_info[col] = {
        "role": "feature",
        "source": ["latitude_deg", "longitude_deg"],
        "transform": "sine/cosine of latitude/longitude (in radians); values in [-1, 1]; not further standardized",
    }

# Document raw lat/lon
for col in ["latitude_deg", "longitude_deg"]:
    normalization_info[col] = {
        "role": "raw_geo",
        "source": [col],
        "transform": "raw degrees; kept for reference/EDA; NOT used as model feature",
    }

# ---------------------------------------------------------------------
# 2. Powerplant presence binary + log capacity
# ---------------------------------------------------------------------
df["has_power_plant"] = (df["total_capacity_mw"] > 0).astype(int)
normalization_info["has_power_plant"] = {
    "role": "feature",
    "source": ["total_capacity_mw"],
    "transform": "binary indicator: 1 if total_capacity_mw > 0, else 0; not standardized",
}

# ---------------------------------------------------------------------
# 3. Log transforms for heavy-tailed features
# ---------------------------------------------------------------------
log_feature_names = []

for col in LOG_TRANSFORM_COLS:
    if col not in df.columns:
        continue  # in case schema changes
    new_col = f"{col}_log"

    # Clip at 0 to avoid log of negative (shouldn't happen but safe)
    df[new_col] = np.log1p(df[col].clip(lower=0))
    log_feature_names.append(new_col)

    normalization_info[new_col] = {
        "role": "feature",
        "source": [col],
        "transform": f"log1p({col}) = log(1 + max({col}, 0)); will then be standardized (mean 0, std 1)",
    }

    # Also mark the original as raw input
    normalization_info[col] = {
        "role": "raw_input",
        "source": [col],
        "transform": "original raw numeric value; NOT used directly by the model (replaced by log-transformed & standardized version)",
    }

# ---------------------------------------------------------------------
# 4. Collect all columns to standardize (logged + direct)
# ---------------------------------------------------------------------
columns_to_standardize = []

for col in DIRECT_STANDARDIZE_COLS:
    if col in df.columns:
        columns_to_standardize.append(col)

columns_to_standardize.extend(log_feature_names)

# ---------------------------------------------------------------------
# 5. Standardize with mean 0, std 1
# ---------------------------------------------------------------------
scaler = StandardScaler()

# Only use rows without NaNs for fitting; fill NaNs with column mean after scaling if needed
X = df[columns_to_standardize].values
scaled_values = scaler.fit_transform(X)

df[columns_to_standardize] = scaled_values

# Document standardized columns
for col in DIRECT_STANDARDIZE_COLS:
    if col in df.columns:
        if col not in normalization_info:
            normalization_info[col] = {}
        normalization_info[col].update(
            {
                "role": normalization_info[col].get("role", "feature"),
                "source": [col],
                "transform": "standardized with StandardScaler (mean 0, std 1) over this dataset",
            }
        )

for col in log_feature_names:
    # We already added a note above; append scaling detail
    normalization_info[col]["transform"] += "; then standardized with StandardScaler (mean 0, std 1)"

# ---------------------------------------------------------------------
# 6. Build feature column list for modeling
# ---------------------------------------------------------------------
feature_columns = []

# Engineered geographic features
feature_columns += ["sin_lat", "cos_lat", "sin_lon", "cos_lon"]

# Binary power feature
feature_columns += ["has_power_plant"]

# Standardized direct features
for col in DIRECT_STANDARDIZE_COLS:
    if col in df.columns:
        feature_columns.append(col)

# Standardized log features
feature_columns += log_feature_names

# You can optionally add more engineered features (e.g., distance_to_metro_log)
# and append them here + to normalization_info.

# ---------------------------------------------------------------------
# 7. Assemble metadata + save
# ---------------------------------------------------------------------
metadata = {
    "id_columns": ID_COLUMNS,
    "target_column": TARGET_COLUMN,
    "feature_columns": feature_columns,
    "normalization": normalization_info,
    "scaler": {
        "type": "StandardScaler",
        "feature_names": columns_to_standardize,
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
    },
}

with open(METADATA_JSON, "w") as f:
    json.dump(metadata, f, indent=2)

# ---------------------------------------------------------------------
# 8. Save normalized CSV (only normalized features + ID + label)
# ---------------------------------------------------------------------
# Determine actual ID column name (could be GEOID or county_fips)
id_col = "county_fips" if "county_fips" in df.columns else "GEOID"
actual_id_columns = [id_col, "county_name", "state_abbr"]

# Select only ID columns, target, and normalized feature columns
columns_to_save = actual_id_columns + [TARGET_COLUMN] + feature_columns

# Only include columns that actually exist in the dataframe
columns_to_save = [col for col in columns_to_save if col in df.columns]

df_output = df[columns_to_save].copy()
df_output.to_csv(OUTPUT_CSV, index=False)

print(f"✅ Saved normalized data to: {OUTPUT_CSV}")
print(f"✅ Saved normalization metadata to: {METADATA_JSON}")
print(f"\nSaved {len(columns_to_save)} columns (ID + target + {len(feature_columns)} normalized features)")
print("\nModel feature columns:")
for c in feature_columns:
    print("  -", c)
