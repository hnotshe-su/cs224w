import pandas as pd
import numpy as np
from pathlib import Path

# ---------------- 1. Load raw powerplant dataset ----------------

input_path = (Path(__file__).parent / "../datasets/powerplants.csv").resolve()
out_path = (Path(__file__).parent / "../../../experiments/Heterogeneous_RGCN_Training/processed_data/Data/unnormalized_features/powerplant_features.csv").resolve()
df = pd.read_csv(input_path)

print(f"Loaded {len(df)} powerplant records from raw dataset")

# ---------------- 2. Build GEOID ----------------

# Drop plants with missing FIPS info (offshore / unassigned)
df = df.dropna(subset=["Plant FIPS state code", "Plant FIPS county code"]).copy()

df["state_fips"] = df["Plant FIPS state code"].astype(str).str.zfill(2)
df["GEOID"] = (
    df["Plant FIPS state code"].astype(str).str.zfill(2)
    + df["Plant FIPS county code"].astype(str).str.zfill(3)
)

df["state_abbr"] = df["Plant state abbreviation"]

# ---------------- 3. Extract specified features ----------------

# Capacity & reliability features
df["plant_nameplate_capacity_mw"] = pd.to_numeric(
    df["Plant nameplate capacity (MW)"],
    errors="coerce",
)

df["plant_capacity_factor"] = pd.to_numeric(
    df["Plant capacity factor"],
    errors="coerce",
)

df["plant_annual_net_generation_mwh"] = pd.to_numeric(
    df["Plant annual net generation (MWh)"],
    errors="coerce",
)

df["number_of_generators"] = pd.to_numeric(
    df["Number of generators"],
    errors="coerce",
)

# Fuel type features (resource mix percentages)
renewables_pct = pd.to_numeric(
    df["Plant total renewables generation percent (resource mix)"],
    errors="coerce",
)
# Convert to 0-1 scale if needed (some datasets use 0-100, others 0-1)
df["plant_total_renewables_generation_percent"] = np.where(
    renewables_pct > 1,
    renewables_pct / 100.0,
    renewables_pct,
)

nuclear_pct = pd.to_numeric(
    df["Plant nuclear generation percent (resource mix)"],
    errors="coerce",
)
# Convert to 0-1 scale if needed
df["plant_nuclear_generation_percent"] = np.where(
    nuclear_pct > 1,
    nuclear_pct / 100.0,
    nuclear_pct,
)

# CHP flag (convert Yes/No to binary)
chp_flag = df["Combined heat and power (CHP) plant adjustment flag"]
df["combined_heat_and_power_chp_plant_adjustment_flag"] = (
    chp_flag.str.strip().str.upper() == "YES"
).astype(int)

# ---------------- 4. Create cleaned dataset with identifiers ----------------

powerplants_clean = df[[
    "GEOID",
    "state_abbr",
    "Plant FIPS county code",
    "Plant county name",
    "DOE/EIA ORIS plant or facility code",
    "Plant name",
    "Plant latitude",
    "Plant longitude",
    # Capacity & reliability
    "plant_nameplate_capacity_mw",
    "plant_capacity_factor",
    "plant_annual_net_generation_mwh",
    "number_of_generators",
    # Fuel type
    "plant_total_renewables_generation_percent",
    "plant_nuclear_generation_percent",
    # CHP flag
    "combined_heat_and_power_chp_plant_adjustment_flag",
]].copy()

# Rename columns for consistency
powerplants_clean = powerplants_clean.rename(columns={
    "Plant FIPS county code": "county_fips",
    "Plant county name": "county_name",
    "DOE/EIA ORIS plant or facility code": "oris_code",
    "Plant name": "plant_name",
    "Plant latitude": "latitude",
    "Plant longitude": "longitude",
})

# ---------------- 5. Data cleaning ----------------

# Remove any rows with invalid GEOID (should be 5 digits)
powerplants_clean = powerplants_clean[
    powerplants_clean["GEOID"].astype(str).str.len() == 5
].copy()

# Clean negative values for capacity and generation
powerplants_clean["plant_nameplate_capacity_mw"] = powerplants_clean[
    "plant_nameplate_capacity_mw"
].clip(lower=0)

powerplants_clean["plant_annual_net_generation_mwh"] = powerplants_clean[
    "plant_annual_net_generation_mwh"
].clip(lower=0)

# Clip capacity factor to [0, 1] (should be between 0 and 1)
powerplants_clean["plant_capacity_factor"] = powerplants_clean[
    "plant_capacity_factor"
].clip(lower=0, upper=1)

# Clip renewable and nuclear percentages to [0, 1]
powerplants_clean["plant_total_renewables_generation_percent"] = powerplants_clean[
    "plant_total_renewables_generation_percent"
].clip(lower=0, upper=1)

powerplants_clean["plant_nuclear_generation_percent"] = powerplants_clean[
    "plant_nuclear_generation_percent"
].clip(lower=0, upper=1)

# Ensure number of generators is at least 1 if capacity > 0
powerplants_clean["number_of_generators"] = np.where(
    (powerplants_clean["plant_nameplate_capacity_mw"] > 0) & 
    (powerplants_clean["number_of_generators"].isna() | (powerplants_clean["number_of_generators"] < 1)),
    1,
    powerplants_clean["number_of_generators"]
)

# ---------------- 6. Missing data analysis ----------------

print(f"\n{'='*60}")
print("MISSING DATA BREAKDOWN (Column by Column)")
print(f"{'='*60}")

missing_data = powerplants_clean.isnull().sum()
missing_pct = (missing_data / len(powerplants_clean)) * 100

missing_df = pd.DataFrame({
    'Column': missing_data.index,
    'Missing Count': missing_data.values,
    'Missing Percentage': missing_pct.values
})

# Sort by missing count (descending) and only show columns with missing data
missing_df = missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False)

if len(missing_df) > 0:
    print(f"\nColumns with missing data ({len(missing_df)} out of {len(powerplants_clean.columns)} columns):")
    print(missing_df.to_string(index=False))
    print(f"\nTotal rows: {len(powerplants_clean)}")
else:
    print("\n✓ No missing data found in any column!")

# Also show a summary of all columns (including those with no missing data)
print(f"\n{'='*60}")
print("COMPLETE MISSING DATA SUMMARY (All Columns)")
print(f"{'='*60}")
all_missing_summary = pd.DataFrame({
    'Column': powerplants_clean.columns,
    'Missing Count': [powerplants_clean[col].isnull().sum() for col in powerplants_clean.columns],
    'Missing Percentage': [(powerplants_clean[col].isnull().sum() / len(powerplants_clean)) * 100 
                          for col in powerplants_clean.columns],
    'Non-Missing Count': [powerplants_clean[col].notna().sum() for col in powerplants_clean.columns]
})
print(all_missing_summary.to_string(index=False))

# Store missing counts before imputation for summary report
nan_counts_before = powerplants_clean.isna().sum()

# ---------------- 7. Impute missing values using specified strategies ----------------

print(f"\n{'='*60}")
print("IMPUTING MISSING VALUES")
print(f"{'='*60}")

# Extract state abbreviation for grouping
# We'll use state_abbr for grouping (already available in the dataframe)

def impute_plant_name_with_oris(df):
    """Impute missing plant_name with 'Unknown_{oris_code}'"""
    missing_mask = df["plant_name"].isna()
    if not missing_mask.any():
        return df
    
    n_missing = missing_mask.sum()
    df.loc[missing_mask, "plant_name"] = "Unknown_" + df.loc[missing_mask, "oris_code"].astype(str)
    print(f"  plant_name: {n_missing} missing values imputed with 'Unknown_{{oris_code}}'")
    return df

def impute_state_median(df, col):
    """Impute missing values with median by state"""
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing_before = missing_mask.sum()
    print(f"  {col}: {n_missing_before} missing values")
    
    # Calculate state medians
    state_medians = df.groupby("state_abbr")[col].median()
    
    # Impute with state median
    df.loc[missing_mask, col] = df.loc[missing_mask, "state_abbr"].map(state_medians)
    
    # Check if any are still missing (e.g., if a state has no non-missing values)
    missing_mask_after = df[col].isna()
    if missing_mask_after.any():
        # Fallback to national median
        national_median = df[col].median()
        df.loc[missing_mask_after, col] = national_median
        print(f"    - After state_median: {missing_mask_after.sum()} imputed with national_median = {national_median:.4f}")
    else:
        print(f"    - All imputed with state medians")
    
    return df

def impute_mode(df, col):
    """Impute missing values with mode (most common value)"""
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing = missing_mask.sum()
    mode_value = df[col].mode()
    if len(mode_value) > 0:
        impute_value = mode_value.iloc[0]
        df.loc[missing_mask, col] = impute_value
        print(f"  {col}: {n_missing} missing values imputed with mode = {impute_value}")
    else:
        # If no mode exists, use median as fallback
        median_value = df[col].median()
        df.loc[missing_mask, col] = median_value
        print(f"  {col}: {n_missing} missing values imputed with median = {median_value} (no mode available)")
    return df

def impute_constant(df, col, value, rationale=""):
    """Impute missing values with a constant value."""
    missing_mask = df[col].isna()
    if not missing_mask.any():
        return df
    
    n_missing = missing_mask.sum()
    df.loc[missing_mask, col] = value
    if rationale:
        print(f"  {col}: {n_missing} missing values imputed with constant {value}")
        print(f"    └─ Rationale: {rationale}")
    else:
        print(f"  {col}: {n_missing} missing values imputed with constant {value}")
    return df

# Apply imputation strategies
print("\nApplying imputation strategies:\n")

# plant_name: Impute with "Unknown_{oris_code}"
powerplants_clean = impute_plant_name_with_oris(powerplants_clean)

# plant_nameplate_capacity_mw: Median by state
powerplants_clean = impute_state_median(powerplants_clean, "plant_nameplate_capacity_mw")

# number_of_generators: Mode (most common value)
powerplants_clean = impute_mode(powerplants_clean, "number_of_generators")

# plant_capacity_factor: Median by state
powerplants_clean = impute_state_median(powerplants_clean, "plant_capacity_factor")

# plant_annual_net_generation_mwh: Median by state
powerplants_clean = impute_state_median(powerplants_clean, "plant_annual_net_generation_mwh")

# plant_total_renewables_generation_percent: Impute 0 (non-renewable plant)
powerplants_clean = impute_constant(
    powerplants_clean, 
    "plant_total_renewables_generation_percent", 
    0.0,
    "non-renewable plant"
)

# plant_nuclear_generation_percent: Impute 0 (non-nuclear plant)
powerplants_clean = impute_constant(
    powerplants_clean, 
    "plant_nuclear_generation_percent", 
    0.0,
    "non-nuclear plant"
)

# Verify no missing values remain
remaining_missing = powerplants_clean.isna().sum().sum()
print(f"\n  Remaining missing values after imputation: {remaining_missing}")
print(f"{'='*60}")

# ---------------- 7.5. Generate Imputation Summary Report ----------------

print(f"\n{'='*60}")
print("IMPUTATION SUMMARY REPORT")
print(f"{'='*60}\n")

# Re-check missing values after imputation for verification
nan_counts_after = powerplants_clean.isna().sum()
total_records = len(powerplants_clean)

print("Detailed Imputation Results by Column:")
print(f"{'='*60}\n")

# plant_name
if "plant_name" in powerplants_clean.columns:
    missing_before = nan_counts_before["plant_name"]
    missing_after = nan_counts_after["plant_name"]
    if missing_before > 0:
        print(f"plant_name: {missing_before} missing values ({missing_before/total_records*100:.2f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully with 'Unknown_{{oris_code}}'")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# plant_nameplate_capacity_mw
if "plant_nameplate_capacity_mw" in powerplants_clean.columns:
    missing_before = nan_counts_before["plant_nameplate_capacity_mw"]
    missing_after = nan_counts_after["plant_nameplate_capacity_mw"]
    if missing_before > 0:
        print(f"plant_nameplate_capacity_mw: {missing_before} missing values ({missing_before/total_records*100:.2f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using median by state")
            print(f"    └─ Strategy: state_median → national_median (if needed)")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# number_of_generators
if "number_of_generators" in powerplants_clean.columns:
    missing_before = nan_counts_before["number_of_generators"]
    missing_after = nan_counts_after["number_of_generators"]
    if missing_before > 0:
        mode_value = powerplants_clean["number_of_generators"].mode()
        mode_str = str(mode_value.iloc[0]) if len(mode_value) > 0 else "N/A"
        print(f"number_of_generators: {missing_before} missing values ({missing_before/total_records*100:.2f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully with mode (most common value)")
            print(f"    └─ Mode value: {mode_str}")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# plant_capacity_factor
if "plant_capacity_factor" in powerplants_clean.columns:
    missing_before = nan_counts_before["plant_capacity_factor"]
    missing_after = nan_counts_after["plant_capacity_factor"]
    if missing_before > 0:
        print(f"plant_capacity_factor: {missing_before} missing values ({missing_before/total_records*100:.2f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using median by state")
            print(f"    └─ Strategy: state_median → national_median (if needed)")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# plant_annual_net_generation_mwh
if "plant_annual_net_generation_mwh" in powerplants_clean.columns:
    missing_before = nan_counts_before["plant_annual_net_generation_mwh"]
    missing_after = nan_counts_after["plant_annual_net_generation_mwh"]
    if missing_before > 0:
        print(f"plant_annual_net_generation_mwh: {missing_before} missing values ({missing_before/total_records*100:.2f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed successfully using median by state")
            print(f"    └─ Strategy: state_median → national_median (if needed)")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# plant_total_renewables_generation_percent
if "plant_total_renewables_generation_percent" in powerplants_clean.columns:
    missing_before = nan_counts_before["plant_total_renewables_generation_percent"]
    missing_after = nan_counts_after["plant_total_renewables_generation_percent"]
    if missing_before > 0:
        print(f"plant_total_renewables_generation_percent: {missing_before} missing values ({missing_before/total_records*100:.2f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed with constant value 0.0")
            print(f"    └─ Rationale: non-renewable plant")
        else:
            print(f"  ⚠ Warning: {missing_after} values still missing after imputation")
        print()

# plant_nuclear_generation_percent
if "plant_nuclear_generation_percent" in powerplants_clean.columns:
    missing_before = nan_counts_before["plant_nuclear_generation_percent"]
    missing_after = nan_counts_after["plant_nuclear_generation_percent"]
    if missing_before > 0:
        print(f"plant_nuclear_generation_percent: {missing_before} missing values ({missing_before/total_records*100:.2f}%)")
        if missing_after == 0:
            print(f"  ✓ All imputed with constant value 0.0")
            print(f"    └─ Rationale: non-nuclear plant")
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

# ---------------- 8. Report NaN counts for final dataset (POST-IMPUTATION) ----------------

print(f"\n{'='*60}")
print("MISSING DATA ANALYSIS - FINAL DATASET (POST-IMPUTATION)")
print(f"{'='*60}")
print(f"\nTotal records: {len(powerplants_clean)}")
print(f"{'Column':<45} {'Missing':<10} {'Percentage':<12}")
print(f"{'-'*70}")

nan_counts_final = powerplants_clean.isna().sum()
total = len(powerplants_clean)

# Sort by missing count (descending)
sorted_cols = nan_counts_final.sort_values(ascending=False)

for col in sorted_cols.index:
    count = nan_counts_final[col]
    pct = (count/total)*100 if total > 0 else 0
    print(f"{col:<45} {count:<10} {pct:>10.2f}%")

# Summary
total_missing = nan_counts_final.sum()
total_values = total * len(powerplants_clean.columns)
overall_pct = (total_missing/total_values)*100 if total_values > 0 else 0
print(f"{'-'*70}")
print(f"Total missing values: {total_missing} ({overall_pct:.2f}% of all values)")
print(f"Columns with missing data: {(nan_counts_final > 0).sum()} / {len(powerplants_clean.columns)}")
print(f"{'='*60}")

# ---------------- 9. Save clean dataset ----------------

out_path.parent.mkdir(parents=True, exist_ok=True)
powerplants_clean.to_csv(out_path, index=False)

print(f"\n{'='*60}")
print(f"Saved {len(powerplants_clean)} powerplant records to {out_path}")
print(f"{'='*60}")
print(f"\nNumber of powerplants: {len(powerplants_clean)}")
print(f"\nColumns ({len(powerplants_clean.columns)}): {list(powerplants_clean.columns)}")
print(f"\nSample data:")
print(powerplants_clean.head(10))
print(f"\nSummary statistics:")
print(powerplants_clean.describe())
