import pandas as pd
import numpy as np
from pathlib import Path

# ---------------- 1. Define paths ----------------

base_path = Path(__file__).parent.parent
BASE_DIR = Path(__file__).parent
out_path = BASE_DIR.parent.parent.parent / "experiments" / "Heterogeneous_RGCN_Training" / "processed_data"/"Data" / "unnormalized_features"/"county_features.csv"

# Input files
county_master_path = base_path / "county_master_clean.csv"
counties_eia_path = base_path / "counties_eia_clean.csv"
fcc_path = base_path / "fcc_clean.csv"
nri_hazard_path = base_path / "nri_hazard_clean.csv"
ookla_path = base_path / "ookla_clean.csv"

print("Loading county data files...")
print(f"  - County Master: {county_master_path}")
print(f"  - Counties EIA: {counties_eia_path}")
print(f"  - FCC: {fcc_path}")
print(f"  - NRI Hazard: {nri_hazard_path}")
print(f"  - Ookla: {ookla_path}")

# ---------------- 2. Load all datasets ----------------

# County master (geography, demographics, labor)
county_master = pd.read_csv(county_master_path)
print(f"\nLoaded {len(county_master)} records from county_master_clean.csv")

# Counties EIA (electricity rates)
counties_eia = pd.read_csv(counties_eia_path)
print(f"Loaded {len(counties_eia)} records from counties_eia_clean.csv")

# FCC (fiber connectivity)
fcc = pd.read_csv(fcc_path)
print(f"Loaded {len(fcc)} records from fcc_clean.csv")

# NRI Hazard (risk scores)
nri_hazard = pd.read_csv(nri_hazard_path)
print(f"Loaded {len(nri_hazard)} records from nri_hazard_clean.csv")

# Ookla (internet speed/latency)
ookla = pd.read_csv(ookla_path)
print(f"Loaded {len(ookla)} records from ookla_clean.csv")

# ---------------- 2.5. Analyze missing data per column in input files ----------------

print(f"\n{'='*60}")
print("MISSING DATA ANALYSIS - INPUT FILES")
print(f"{'='*60}")

def print_missing_data_analysis(df, name):
    """Print per-column missing data breakdown for a dataframe"""
    print(f"\n{name}:")
    print(f"  Total records: {len(df)}")
    print(f"  {'Column':<35} {'Missing':<10} {'Percentage':<12}")
    print(f"  {'-'*60}")
    
    nan_counts = df.isna().sum()
    total = len(df)
    
    # Sort by missing count (descending)
    sorted_cols = nan_counts.sort_values(ascending=False)
    
    for col in sorted_cols.index:
        count = nan_counts[col]
        pct = (count/total)*100 if total > 0 else 0
        if count > 0:  # Only show columns with missing data
            print(f"  {col:<35} {count:<10} {pct:>10.2f}%")
    
    # Summary
    total_missing = nan_counts.sum()
    total_values = total * len(df.columns)
    overall_pct = (total_missing/total_values)*100 if total_values > 0 else 0
    print(f"  {'-'*60}")
    print(f"  Total missing values: {total_missing} ({overall_pct:.2f}% of all values)")
    print(f"  Columns with missing data: {(nan_counts > 0).sum()} / {len(df.columns)}")

# Analyze each input file
print_missing_data_analysis(county_master, "County Master")
print_missing_data_analysis(counties_eia, "Counties EIA")
print_missing_data_analysis(fcc, "FCC")
print_missing_data_analysis(nri_hazard, "NRI Hazard")
print_missing_data_analysis(ookla, "Ookla")

# ---------------- 3. Merge datasets on GEOID ----------------

print(f"\n{'='*60}")
print("Merging datasets on GEOID...")
print(f"{'='*60}")

# Start with county_master as the base (it has the most comprehensive data)
county_features = county_master.copy()

# Merge counties_eia (electricity rates)
county_features = county_features.merge(
    counties_eia[["GEOID", "electricity_cost_cents_per_kwh"]],
    on="GEOID",
    how="left",
)
print(f"After merging counties_eia: {len(county_features)} records")

# Merge fcc (fiber connectivity)
county_features = county_features.merge(
    fcc[["GEOID", "Fiber_1000_100_cov", "Fiber_100_20_cov"]],
    on="GEOID",
    how="left",
)
print(f"After merging fcc: {len(county_features)} records")

# Merge nri_hazard (risk scores)
county_features = county_features.merge(
    nri_hazard[["GEOID", "risk_score", "eal_score", "resl_score"]],
    on="GEOID",
    how="left",
)
print(f"After merging nri_hazard: {len(county_features)} records")

# Merge ookla (internet speed/latency)
county_features = county_features.merge(
    ookla[["GEOID", "Avg_download_mbps", "Avg_upload_mbps", "Avg_latency_ms"]],
    on="GEOID",
    how="left",
)
print(f"After merging ookla: {len(county_features)} records")

# ---------------- 4. Select and rename columns to match requested features ----------------

print(f"\n{'='*60}")
print("Selecting and renaming columns...")
print(f"{'='*60}")

# Create the final dataset with requested feature names
county_features_final = pd.DataFrame()

# ID columns
county_features_final["GEOID"] = county_features["GEOID"]
county_features_final["county_name"] = county_features["county_name"]
county_features_final["state_abbr"] = county_features["state_abbr"]

# Geography & Climate
county_features_final["land_area_km2"] = county_features["land_area_km2"]
county_features_final["latitude_deg"] = county_features["latitude_deg"]
county_features_final["longitude_deg"] = county_features["longitude_deg"]
county_features_final["avg_temp_noaa"] = county_features["avg_temp_noaa"]
county_features_final["altitude_m"] = county_features["altitude_m"]
county_features_final["risk_score"] = county_features["risk_score"]
county_features_final["eal_score"] = county_features["eal_score"]
county_features_final["resl_score"] = county_features["resl_score"]

# Demographics / Labor
county_features_final["population_density"] = county_features["population_density_per_km2"]
county_features_final["population"] = county_features["population_2019"]
county_features_final["avg_income"] = county_features["avg_income"]
county_features_final["poverty_rate"] = county_features["poverty_rate"]
county_features_final["unemployment_rate"] = county_features["unemployment_rate_2020"]
county_features_final["housing_costs"] = county_features["housing_costs"]

# Network Connectivity
county_features_final["fiber_1000_100_cov"] = county_features["Fiber_1000_100_cov"]
county_features_final["fiber_100_20_cov"] = county_features["Fiber_100_20_cov"]
county_features_final["avg_download_mbps"] = county_features["Avg_download_mbps"]
county_features_final["avg_upload_mbps"] = county_features["Avg_upload_mbps"]
county_features_final["avg_latency_ms"] = county_features["Avg_latency_ms"]

# Power
county_features_final["avg_electricity_rate"] = county_features["electricity_cost_cents_per_kwh"]

# ---------------- 5. Data cleaning and validation ----------------

print(f"\n{'='*60}")
print("Data cleaning and validation...")
print(f"{'='*60}")

# Ensure GEOID is string and properly formatted (5 digits)
county_features_final["GEOID"] = county_features_final["GEOID"].astype(str).str.zfill(5)

# Remove rows with invalid GEOID
county_features_final = county_features_final[
    county_features_final["GEOID"].str.len() == 5
].copy()

# Clean negative values where applicable
numeric_cols = [
    "land_area_km2", "latitude_deg", "longitude_deg", "avg_temp_noaa", "altitude_m",
    "risk_score", "eal_score", "resl_score",
    "population_density", "population", "avg_income", "poverty_rate", "unemployment_rate", "housing_costs",
    "fiber_1000_100_cov", "fiber_100_20_cov", "avg_download_mbps", "avg_upload_mbps", "avg_latency_ms",
    "avg_electricity_rate"
]

for col in numeric_cols:
    if col in county_features_final.columns:
        # Clip negative values to 0 for most columns
        if col not in ["latitude_deg", "longitude_deg", "avg_temp_noaa"]:  # These can be negative
            county_features_final[col] = county_features_final[col].clip(lower=0)

# Clip percentages/rates to reasonable ranges
if "fiber_1000_100_cov" in county_features_final.columns:
    county_features_final["fiber_1000_100_cov"] = county_features_final["fiber_1000_100_cov"].clip(lower=0, upper=100)
if "fiber_100_20_cov" in county_features_final.columns:
    county_features_final["fiber_100_20_cov"] = county_features_final["fiber_100_20_cov"].clip(lower=0, upper=100)
if "poverty_rate" in county_features_final.columns:
    county_features_final["poverty_rate"] = county_features_final["poverty_rate"].clip(lower=0, upper=1)
if "unemployment_rate" in county_features_final.columns:
    county_features_final["unemployment_rate"] = county_features_final["unemployment_rate"].clip(lower=0, upper=1)

# ---------------- 6. Report NaN counts before imputation ----------------

print(f"\n{'='*60}")
print("MISSING DATA ANALYSIS - BEFORE IMPUTATION")
print(f"{'='*60}")
print(f"\nTotal records: {len(county_features_final)}")
print(f"{'Column':<35} {'Missing':<10} {'Percentage':<12}")
print(f"{'-'*60}")

nan_counts_before = county_features_final.isna().sum()
total = len(county_features_final)

# Sort by missing count (descending)
sorted_cols_before = nan_counts_before.sort_values(ascending=False)

for col in sorted_cols_before.index:
    count = nan_counts_before[col]
    pct = (count/total)*100 if total > 0 else 0
    if count > 0:  # Only show columns with missing data
        print(f"{col:<35} {count:<10} {pct:>10.2f}%")

# Summary
total_missing_before = nan_counts_before.sum()
total_values = total * len(county_features_final.columns)
overall_pct_before = (total_missing_before/total_values)*100 if total_values > 0 else 0
print(f"{'-'*60}")
print(f"Total missing values: {total_missing_before} ({overall_pct_before:.2f}% of all values)")
print(f"Columns with missing data: {(nan_counts_before > 0).sum()} / {len(county_features_final.columns)}")
print(f"{'='*60}")

# ---------------- 7. Impute missing values using hierarchical strategies ----------------

print(f"\n{'='*60}")
print("IMPUTING MISSING VALUES")
print(f"{'='*60}")

# Extract state FIPS code from GEOID (first 2 digits)
county_features_final["state_fips"] = county_features_final["GEOID"].str[:2]

def impute_hierarchical_median(df, col, steps):
    """
    Impute missing values using hierarchical median strategy.
    Steps are applied in order (e.g., ["state_median", "national_median"])
    """
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing_before = missing_mask.sum()
    print(f"  {col}: {n_missing_before} missing values")
    
    # Pre-calculate national median from original data for accuracy
    national_median = df[col].median() if "national_median" in steps else None
    
    # Apply steps in order
    for step in steps:
        if step == "state_median":
            # Calculate state medians (excluding NaN values)
            state_medians = df.groupby("state_fips")[col].median()
            # Impute with state median
            df.loc[missing_mask, col] = df.loc[missing_mask, "state_fips"].map(state_medians)
            missing_mask = df[col].isna()
            if not missing_mask.any():
                break
            print(f"    - After state_median: {missing_mask.sum()} still missing")
        
        elif step == "national_median":
            # Use pre-calculated national median from original data
            if national_median is not None:
                df.loc[missing_mask, col] = national_median
                missing_mask = df[col].isna()
                print(f"    - After national_median: {missing_mask.sum()} still missing (used median = {national_median:.4f})")
    
    return df

def impute_state_median_with_fallback(df, col, fallback="national_median"):
    """
    Impute missing values using state median, with fallback to national median.
    """
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing_before = missing_mask.sum()
    print(f"  {col}: {n_missing_before} missing values")
    
    # Calculate national median from original data (before state imputation) for fallback
    national_median = df[col].median() if fallback == "national_median" else None
    
    # Calculate state medians
    state_medians = df.groupby("state_fips")[col].median()
    # Impute with state median
    df.loc[missing_mask, col] = df.loc[missing_mask, "state_fips"].map(state_medians)
    
    # Check if any are still missing after state median
    missing_mask = df[col].isna()
    if missing_mask.any() and fallback == "national_median" and national_median is not None:
        df.loc[missing_mask, col] = national_median
        print(f"    - After state_median: {missing_mask.sum()} imputed with national_median = {national_median:.4f}")
    elif missing_mask.any():
        print(f"    - After state_median: {missing_mask.sum()} still missing")
    
    return df

def impute_constant(df, col, value):
    """Impute missing values with a constant value."""
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing = missing_mask.sum()
    df.loc[missing_mask, col] = value
    print(f"  {col}: {n_missing} missing values imputed with constant {value}")
    return df

def impute_national_median(df, col):
    """Impute missing values with national median."""
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing = missing_mask.sum()
    national_median = df[col].median()
    df.loc[missing_mask, col] = national_median
    print(f"  {col}: {n_missing} missing values imputed with national_median = {national_median:.4f}")
    return df

# Apply imputation strategies according to the specified strategy
print("\nApplying imputation strategies:\n")

# Hierarchical median: state_median -> national_median
county_features_final = impute_hierarchical_median(
    county_features_final, "avg_latency_ms", ["state_median", "national_median"]
)
county_features_final = impute_hierarchical_median(
    county_features_final, "avg_download_mbps", ["state_median", "national_median"]
)
county_features_final = impute_hierarchical_median(
    county_features_final, "avg_upload_mbps", ["state_median", "national_median"]
)
county_features_final = impute_hierarchical_median(
    county_features_final, "poverty_rate", ["state_median", "national_median"]
)
county_features_final = impute_hierarchical_median(
    county_features_final, "unemployment_rate", ["state_median", "national_median"]
)

# State median with national median fallback
county_features_final = impute_state_median_with_fallback(
    county_features_final, "avg_electricity_rate", fallback="national_median"
)

# Constant imputation (0.0)
county_features_final = impute_constant(county_features_final, "fiber_1000_100_cov", 0.0)
county_features_final = impute_constant(county_features_final, "fiber_100_20_cov", 0.0)

# National median
county_features_final = impute_national_median(county_features_final, "risk_score")
county_features_final = impute_national_median(county_features_final, "eal_score")
county_features_final = impute_national_median(county_features_final, "resl_score")

# Remove the temporary state_fips column
county_features_final = county_features_final.drop(columns=["state_fips"])

# Verify no missing values remain
remaining_missing = county_features_final.isna().sum().sum()
print(f"\n  Remaining missing values after imputation: {remaining_missing}")
print(f"{'='*60}")

# ---------------- 7.5. Generate Imputation Summary Report ----------------

print(f"\n{'='*60}")
print("IMPUTATION SUMMARY REPORT")
print(f"{'='*60}\n")

# Re-check missing values after imputation for verification
nan_counts_after = county_features_final.isna().sum()
total_records = len(county_features_final)

print("Detailed Imputation Results by Column:")
print(f"{'='*60}\n")

# Hierarchical median columns
hierarchical_cols = [
    "avg_latency_ms", "avg_download_mbps", "avg_upload_mbps",
    "poverty_rate", "unemployment_rate"
]
for col in hierarchical_cols:
    if col in county_features_final.columns:
        missing_before = nan_counts_before[col]
        missing_after = nan_counts_after[col]
        if missing_before > 0:
            # Calculate how many were imputed at each level
            # (This is approximate - in reality we'd need to track during imputation)
            national_median = county_features_final[col].median()
            print(f"{col}: {missing_before} missing values")
            if missing_after == 0:
                print(f"  ✓ All imputed successfully using hierarchical median")
                print(f"    └─ Strategy: state_median → national_median")
                print(f"    └─ Final fallback median: {national_median:.4f}")
            else:
                print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
            print()

# State median with fallback
if "avg_electricity_rate" in county_features_final.columns:
    missing_before = nan_counts_before["avg_electricity_rate"]
    missing_after = nan_counts_after["avg_electricity_rate"]
    if missing_before > 0:
        national_median = county_features_final["avg_electricity_rate"].median()
        print(f"avg_electricity_rate: {missing_before} missing values")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using state median with national fallback")
            print(f"    └─ Final fallback median: {national_median:.4f}")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# Constant imputation
constant_cols = ["fiber_1000_100_cov", "fiber_100_20_cov"]
for col in constant_cols:
    if col in county_features_final.columns:
        missing_before = nan_counts_before[col]
        missing_after = nan_counts_after[col]
        if missing_before > 0:
            print(f"{col}: {missing_before} missing values")
            if missing_after == 0:
                print(f"  ✓ All imputed with constant value 0.0")
                print(f"    └─ Rationale: Missing coverage data = no fiber infrastructure")
            else:
                print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
            print()

# National median
national_cols = ["risk_score", "eal_score", "resl_score"]
for col in national_cols:
    if col in county_features_final.columns:
        missing_before = nan_counts_before[col]
        missing_after = nan_counts_after[col]
        if missing_before > 0:
            national_median = county_features_final[col].median()
            print(f"{col}: {missing_before} missing values")
            if missing_after == 0:
                print(f"  ✓ All imputed with national median: {national_median:.4f}")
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

# ---------------- 8. Report NaN counts for final merged dataset ----------------

print(f"\n{'='*60}")
print("MISSING DATA ANALYSIS - FINAL MERGED DATASET (POST-IMPUTATION)")
print(f"{'='*60}")
print(f"\nTotal records: {len(county_features_final)}")
print(f"{'Column':<35} {'Missing':<10} {'Percentage':<12}")
print(f"{'-'*60}")

nan_counts = county_features_final.isna().sum()
total = len(county_features_final)

# Sort by missing count (descending)
sorted_cols = nan_counts.sort_values(ascending=False)

for col in sorted_cols.index:
    count = nan_counts[col]
    pct = (count/total)*100 if total > 0 else 0
    print(f"{col:<35} {count:<10} {pct:>10.2f}%")

# Summary
total_missing = nan_counts.sum()
total_values = total * len(county_features_final.columns)
overall_pct = (total_missing/total_values)*100 if total_values > 0 else 0
print(f"{'-'*60}")
print(f"Total missing values: {total_missing} ({overall_pct:.2f}% of all values)")
print(f"Columns with missing data: {(nan_counts > 0).sum()} / {len(county_features_final.columns)}")
print(f"{'='*60}")

# ---------------- 9. Save final dataset ----------------

out_path.parent.mkdir(parents=True, exist_ok=True)
county_features_final.to_csv(out_path, index=False)

print(f"\n{'='*60}")
print(f"Saved {len(county_features_final)} county records to {out_path}")
print(f"{'='*60}")
print(f"\nNumber of counties: {len(county_features_final)}")
print(f"\nColumns ({len(county_features_final.columns)}): {list(county_features_final.columns)}")
print(f"\nSample data:")
print(county_features_final.head(10))
print(f"\nSummary statistics:")
print(county_features_final.describe())
