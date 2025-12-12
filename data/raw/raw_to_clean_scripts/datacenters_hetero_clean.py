import pandas as pd
import numpy as np
from pathlib import Path

# ---------------- 1. Load raw datacenter dataset ----------------

input_path = (Path(__file__).parent / "../datasets/datacenters.csv").resolve()
out_path = (Path(__file__).parent / "../../../experiments/Heterogeneous_RGCN_Training/processed_data/Data/unnormalized_features/datacenter_features.csv").resolve()
df = pd.read_csv(input_path)

print(f"Loaded {len(df)} datacenter records from raw dataset")

# ---------------- 2. Build GEOID ----------------

# Drop datacenters with missing FIPS info
df = df.dropna(subset=["COUNTY_FIPS_CODE"]).copy()

# Convert COUNTY_FIPS_CODE to string and pad to 5 digits (GEOID format)
df["GEOID"] = df["COUNTY_FIPS_CODE"].astype(str).str.zfill(5)

df["state_abbr"] = df["STATE_CODE"]

# ---------------- 3. Extract specified features ----------------

# Scale & Capacity features
df["SELECTED_POWER_CAPACITY_MW"] = pd.to_numeric(
    df["SELECTED_POWER_CAPACITY_MW"],
    errors="coerce",
)

df["TOT_DATACENTER_SPACE_SQFT"] = pd.to_numeric(
    df["TOT_DATACENTER_SPACE_SQFT"],
    errors="coerce",
)

# Note: SITE_ACREAGE, TOT_NUM_GENERATORS, YEARLY_PUE, and AVG_MARKET_POWER_COST
# are excluded due to high missing data rates (>40%)

# ---------------- 4. Create cleaned dataset with identifiers ----------------

datacenters_clean = df[[
    "GEOID",
    "state_abbr",
    "COUNTY_FIPS_CODE",
    "COUNTY_NAME",
    "ATERIO_DATA_CENTER_UID",
    "DATA_CENTER_BUILDING_NAME",
    "LOCATION_LATITUDE",
    "LOCATION_LONGITUDE",
    # Scale & Capacity
    "SELECTED_POWER_CAPACITY_MW",
    "TOT_DATACENTER_SPACE_SQFT",
    # Note: Excluded columns with high missing data:
    # - SITE_ACREAGE (43.1% missing)
    # - TOT_NUM_GENERATORS (74.9% missing)
    # - YEARLY_PUE (88.6% missing)
    # - AVG_MARKET_POWER_COST (80.3% missing)
]].copy()

# Rename columns for consistency
datacenters_clean = datacenters_clean.rename(columns={
    "COUNTY_FIPS_CODE": "county_fips",
    "COUNTY_NAME": "county_name",
    "ATERIO_DATA_CENTER_UID": "datacenter_uid",
    "DATA_CENTER_BUILDING_NAME": "building_name",
    "LOCATION_LATITUDE": "latitude",
    "LOCATION_LONGITUDE": "longitude",
})

# ---------------- 5. Data cleaning ----------------

# Remove any rows with invalid GEOID (should be 5 digits)
datacenters_clean = datacenters_clean[
    datacenters_clean["GEOID"].astype(str).str.len() == 5
].copy()

# Clean negative values for capacity and space
datacenters_clean["SELECTED_POWER_CAPACITY_MW"] = datacenters_clean[
    "SELECTED_POWER_CAPACITY_MW"
].clip(lower=0)

datacenters_clean["TOT_DATACENTER_SPACE_SQFT"] = datacenters_clean[
    "TOT_DATACENTER_SPACE_SQFT"
].clip(lower=0)

# ---------------- 6. Report NaN counts before imputation ----------------

print(f"\n{'='*60}")
print("MISSING DATA ANALYSIS - BEFORE IMPUTATION")
print(f"{'='*60}")
print(f"\nTotal records: {len(datacenters_clean)}")
print(f"{'Column':<40} {'Missing':<10} {'Percentage':<12}")
print(f"{'-'*65}")

nan_counts_before = datacenters_clean.isna().sum()
total = len(datacenters_clean)

# Sort by missing count (descending)
sorted_cols_before = nan_counts_before.sort_values(ascending=False)

for col in sorted_cols_before.index:
    count = nan_counts_before[col]
    pct = (count/total)*100 if total > 0 else 0
    if count > 0:  # Only show columns with missing data
        print(f"{col:<40} {count:<10} {pct:>10.2f}%")

# Summary
total_missing_before = nan_counts_before.sum()
total_values = total * len(datacenters_clean.columns)
overall_pct_before = (total_missing_before/total_values)*100 if total_values > 0 else 0
print(f"{'-'*65}")
print(f"Total missing values: {total_missing_before} ({overall_pct_before:.2f}% of all values)")
print(f"Columns with missing data: {(nan_counts_before > 0).sum()} / {len(datacenters_clean.columns)}")
print(f"{'='*60}")

# ---------------- 7. Impute missing values using specified strategies ----------------

print(f"\n{'='*60}")
print("IMPUTING MISSING VALUES")
print(f"{'='*60}")

# Load county features to get latitude/longitude centroids
county_features_path = (Path(__file__).parent / "../../processed/heterogeneous_data/unnormalized_features/county_features_unnormalized.csv").resolve()
if county_features_path.exists():
    print(f"\nLoading county features from: {county_features_path}")
    county_features = pd.read_csv(county_features_path)
    county_features["GEOID"] = county_features["GEOID"].astype(str).str.zfill(5)
    # Create mapping from GEOID to county centroids
    county_centroids = county_features.set_index("GEOID")[["latitude_deg", "longitude_deg"]].to_dict("index")
    print(f"Loaded {len(county_features)} county records with centroids")
else:
    print(f"Warning: County features file not found at {county_features_path}")
    print("  Latitude/longitude imputation will be skipped")
    county_centroids = {}

def impute_county_centroid(df, col, centroid_col):
    """
    Impute missing latitude/longitude values using county centroid from county features table.
    """
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing_before = missing_mask.sum()
    print(f"  {col}: {n_missing_before} missing values")
    
    if not county_centroids:
        print(f"    ⚠ Warning: County centroids not available, skipping imputation")
        return df
    
    # Impute using county centroid
    imputed_count = 0
    for idx in df[missing_mask].index:
        geoid = df.loc[idx, "GEOID"]
        if geoid in county_centroids:
            df.loc[idx, col] = county_centroids[geoid][centroid_col]
            imputed_count += 1
    
    missing_mask_after = df[col].isna()
    n_missing_after = missing_mask_after.sum()
    
    if n_missing_after == 0:
        print(f"    ✓ All {n_missing_before} missing values imputed using county centroid")
    else:
        print(f"    ✓ {imputed_count} values imputed, {n_missing_after} still missing (GEOID not found in county features)")
    
    return df

def impute_state_median(df, col):
    """
    Impute missing values using median by state (state_abbr).
    """
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing_before = missing_mask.sum()
    print(f"  {col}: {n_missing_before} missing values")
    
    # Calculate state medians (excluding NaN values)
    state_medians = df.groupby("state_abbr")[col].median()
    
    # Impute with state median
    df.loc[missing_mask, col] = df.loc[missing_mask, "state_abbr"].map(state_medians)
    
    # Check if any are still missing after state median
    missing_mask_after = df[col].isna()
    n_missing_after = missing_mask_after.sum()
    
    if n_missing_after == 0:
        print(f"    ✓ All {n_missing_before} missing values imputed using state median")
    else:
        # Fallback to national median if state median is also missing
        national_median = df[col].median()
        df.loc[missing_mask_after, col] = national_median
        print(f"    ✓ {n_missing_before - n_missing_after} imputed with state median, {n_missing_after} with national median = {national_median:.4f}")
    
    return df

# Apply imputation strategies
print("\nApplying imputation strategies:\n")

# Latitude: County centroid
datacenters_clean = impute_county_centroid(datacenters_clean, "latitude", "latitude_deg")

# Longitude: County centroid
datacenters_clean = impute_county_centroid(datacenters_clean, "longitude", "longitude_deg")

# SELECTED_POWER_CAPACITY_MW: Median by state
datacenters_clean = impute_state_median(datacenters_clean, "SELECTED_POWER_CAPACITY_MW")

# TOT_DATACENTER_SPACE_SQFT: Median by state
datacenters_clean = impute_state_median(datacenters_clean, "TOT_DATACENTER_SPACE_SQFT")

# Verify no missing values remain (or report remaining)
remaining_missing = datacenters_clean.isna().sum().sum()
print(f"\n  Remaining missing values after imputation: {remaining_missing}")
print(f"{'='*60}")

# ---------------- 7.5. Generate Imputation Summary Report ----------------

print(f"\n{'='*60}")
print("IMPUTATION SUMMARY REPORT")
print(f"{'='*60}\n")

# Re-check missing values after imputation for verification
nan_counts_after = datacenters_clean.isna().sum()
total_records = len(datacenters_clean)

print("Detailed Imputation Results by Column:")
print(f"{'='*60}\n")

# Latitude imputation
if "latitude" in datacenters_clean.columns:
    missing_before = nan_counts_before["latitude"]
    missing_after = nan_counts_after["latitude"]
    if missing_before > 0:
        print(f"latitude: {missing_before} missing values ({missing_before/total_records*100:.1f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using county centroid (from county features table)")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# Longitude imputation
if "longitude" in datacenters_clean.columns:
    missing_before = nan_counts_before["longitude"]
    missing_after = nan_counts_after["longitude"]
    if missing_before > 0:
        print(f"longitude: {missing_before} missing values ({missing_before/total_records*100:.1f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using county centroid (from county features table)")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# SELECTED_POWER_CAPACITY_MW imputation
if "SELECTED_POWER_CAPACITY_MW" in datacenters_clean.columns:
    missing_before = nan_counts_before["SELECTED_POWER_CAPACITY_MW"]
    missing_after = nan_counts_after["SELECTED_POWER_CAPACITY_MW"]
    if missing_before > 0:
        state_median = datacenters_clean["SELECTED_POWER_CAPACITY_MW"].median()
        print(f"SELECTED_POWER_CAPACITY_MW: {missing_before} missing values ({missing_before/total_records*100:.1f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using median by state")
            print(f"    └─ Final fallback median: {state_median:.4f}")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# TOT_DATACENTER_SPACE_SQFT imputation
if "TOT_DATACENTER_SPACE_SQFT" in datacenters_clean.columns:
    missing_before = nan_counts_before["TOT_DATACENTER_SPACE_SQFT"]
    missing_after = nan_counts_after["TOT_DATACENTER_SPACE_SQFT"]
    if missing_before > 0:
        state_median = datacenters_clean["TOT_DATACENTER_SPACE_SQFT"].median()
        print(f"TOT_DATACENTER_SPACE_SQFT: {missing_before} missing values ({missing_before/total_records*100:.1f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using median by state")
            print(f"    └─ Final fallback median: {state_median:.4f}")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

print(f"{'='*60}")
print("Summary Statistics:")
print(f"{'='*60}")
print(f"Total records: {total_records}")
print(f"Missing values before imputation: {nan_counts_before.sum()}")
print(f"Missing values after imputation: {remaining_missing}")
if nan_counts_before.sum() > 0:
    success_rate = ((nan_counts_before.sum() - remaining_missing) / nan_counts_before.sum()) * 100
    print(f"Imputation success rate: {success_rate:.2f}%")
print(f"Columns with missing data before: {(nan_counts_before > 0).sum()}")
print(f"Columns with missing data after: {(nan_counts_after > 0).sum()}")
print(f"{'='*60}")

# ---------------- 8. Report NaN counts for final dataset ----------------

print(f"\n{'='*60}")
print("MISSING DATA ANALYSIS - FINAL DATASET (POST-IMPUTATION)")
print(f"{'='*60}")
print(f"\nTotal records: {len(datacenters_clean)}")
print(f"{'Column':<40} {'Missing':<10} {'Percentage':<12}")
print(f"{'-'*65}")

nan_counts = datacenters_clean.isna().sum()
total = len(datacenters_clean)

# Sort by missing count (descending)
sorted_cols = nan_counts.sort_values(ascending=False)

for col in sorted_cols.index:
    count = nan_counts[col]
    pct = (count/total)*100 if total > 0 else 0
    if count > 0:  # Only show columns with missing data
        print(f"{col:<40} {count:<10} {pct:>10.2f}%")

# Summary
total_missing = nan_counts.sum()
total_values = total * len(datacenters_clean.columns)
overall_pct = (total_missing/total_values)*100 if total_values > 0 else 0
print(f"{'-'*65}")
print(f"Total missing values: {total_missing} ({overall_pct:.2f}% of all values)")
print(f"Columns with missing data: {(nan_counts > 0).sum()} / {len(datacenters_clean.columns)}")
print(f"{'='*60}")

# ---------------- 9. Save clean dataset ----------------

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
