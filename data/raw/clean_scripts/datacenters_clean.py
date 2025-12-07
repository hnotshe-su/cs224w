import pandas as pd
import numpy as np
from pathlib import Path

# ---------------- 1. Load raw datacenters dataset ----------------

raw_path = (Path(__file__).parent / "../datasets/datacenters.csv").resolve()
df = pd.read_csv(raw_path)

print(f"Loaded {len(df)} datacenter records from raw dataset")

# ---------------- 2. Build GEOID ----------------

# Drop datacenters with missing FIPS info
df = df.dropna(subset=["COUNTY_FIPS_CODE"]).copy()

# Ensure COUNTY_FIPS_CODE is properly formatted as 5-digit string
df["GEOID"] = df["COUNTY_FIPS_CODE"].astype(str).str.zfill(5)

# Extract state abbreviation
df["state_abbr"] = df["STATE_CODE"]

# ---------------- 3. Extract relevant features ----------------

# Power capacity in MW (use SELECTED_POWER_CAPACITY_MW if available, otherwise use estimates)
df["power_capacity_mw"] = pd.to_numeric(
    df["SELECTED_POWER_CAPACITY_MW"],
    errors="coerce",
)

# If SELECTED_POWER_CAPACITY_MW is missing, use ATERIO_EST_TOT_POWER_CAPACITY_MW
df["power_capacity_mw"] = df["power_capacity_mw"].fillna(
    pd.to_numeric(df["ATERIO_EST_TOT_POWER_CAPACITY_MW"], errors="coerce")
)

# Datacenter space in square feet
df["datacenter_space_sqft"] = pd.to_numeric(
    df["TOT_DATACENTER_SPACE_SQFT"],
    errors="coerce",
)

# Total facility space in square feet
df["total_facility_space_sqft"] = pd.to_numeric(
    df["TOT_FACILITY_SPACE_SQFT"],
    errors="coerce",
)

# Site acreage
df["site_acreage"] = pd.to_numeric(
    df["SITE_ACREAGE"],
    errors="coerce",
)

# Location coordinates
df["latitude"] = pd.to_numeric(df["LOCATION_LATITUDE"], errors="coerce")
df["longitude"] = pd.to_numeric(df["LOCATION_LONGITUDE"], errors="coerce")

# Data center stage/status
df["stage"] = df["DATA_CENTER_STAGE"]

# Provider name
df["provider_name"] = df["PROVIDER_NAME"]

# ---------------- 4. Create cleaned dataset ----------------

datacenters_clean = df[[
    "GEOID",
    "state_abbr",
    "COUNTY_NAME",
    "CITY_NAME",
    "latitude",
    "longitude",
    "power_capacity_mw",
    "datacenter_space_sqft",
    "total_facility_space_sqft",
    "site_acreage",
    "stage",
    "provider_name",
    "DATA_CENTER_BUILDING_NAME",
    "DATA_CENTER_CAMPUS_NAME",
]].copy()

# Rename columns to be consistent with other cleaned datasets
datacenters_clean = datacenters_clean.rename(columns={
    "COUNTY_NAME": "county_name",
    "CITY_NAME": "city_name",
    "DATA_CENTER_BUILDING_NAME": "building_name",
    "DATA_CENTER_CAMPUS_NAME": "campus_name",
})

# ---------------- 5. Data cleaning ----------------

# Remove any rows with invalid GEOID (should be 5 digits)
datacenters_clean = datacenters_clean[
    datacenters_clean["GEOID"].str.len() == 5
].copy()

# Clean negative values
datacenters_clean["power_capacity_mw"] = datacenters_clean["power_capacity_mw"].clip(lower=0)
datacenters_clean["datacenter_space_sqft"] = datacenters_clean["datacenter_space_sqft"].clip(lower=0)
datacenters_clean["total_facility_space_sqft"] = datacenters_clean["total_facility_space_sqft"].clip(lower=0)
datacenters_clean["site_acreage"] = datacenters_clean["site_acreage"].clip(lower=0)

# ---------------- 6. Save clean dataset ----------------

out_path = (Path(__file__).parent / "../../processed/cleaned_datasets/datacenters_clean.csv").resolve()
out_path.parent.mkdir(parents=True, exist_ok=True)

datacenters_clean.to_csv(out_path, index=False)

print(f"\n{'='*60}")
print(f"Saved {len(datacenters_clean)} datacenter records to {out_path}")
print(f"{'='*60}")
print(f"\nNumber of datacenters: {len(datacenters_clean)}")
print(f"\nColumns: {list(datacenters_clean.columns)}")
print(f"\nSample data:")
print(datacenters_clean.head(10))
print(f"\nSummary statistics:")
print(datacenters_clean.describe())

