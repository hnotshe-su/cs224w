"""
Merge script to combine all cleaned datasets into a master county-level dataset.
Each row represents a county identified by GEOID (FIPS code).

Missing Value Handling:
    Missing values are handled using domain-knowledge-based imputation strategies:
    
    1. Powerplant/Energy Data (~81% missing):
       - Counties without powerplants → Fill with 0
       - Columns: total_capacity_mw, co2_intensity_lb_per_mwh, renewable_share
       - Rationale: "No generation in this county" is semantically meaningful
    
    2. Ookla Connectivity (~0.3% missing):
       - Rural counties may lack Speedtest samples
       - Fill with state median → national median if state unavailable
       - Columns: avg_download_mbps, avg_upload_mbps, avg_latency_ms
    
    3. Electricity Cost (~0.3% missing):
       - Territories or matching failures
       - Fill with national median
    
    4. Unemployment Rate (~0.2% missing):
       - Outdated County Master input
       - Fill with state median → national median if state unavailable
    
    5. Fiber Coverage (~0.06% missing):
       - FCC suppresses data in very small counties
       - Fill with 0 (no service reported)
       - Columns: fiber_1000_100_cov, fiber_100_20_cov
    
    6. NRI Risk Scores (~0.06% missing):
       - Dissolved/renamed counties missing from FEMA dataset
       - Fill with national median
       - Columns: risk_score, eal_score, resl_score
    
    7. Poverty Rate (<0.1% missing):
       - Very rare data entry issues
       - Fill with state median → national median if state unavailable
"""

import pandas as pd
import os
from pathlib import Path

# Define paths
BASE_DIR = Path(__file__).parent
CLEANED_DIR = BASE_DIR.parent  # data/cleaned

# Output path (route outputs to Homogenous_GCN_Training experiment folder)
PROCESSED_DIR = BASE_DIR.parent.parent.parent / "experiments" / "Homogenous_GCN_Training" / "processed_data"/"Data"
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
OUTPUT_PATH = PROCESSED_DIR / "county_features.csv"

def load_datasets():
    """Load all cleaned datasets."""
    datasets = {}
    
    # Load county master (base dataset)
    datasets['county_master'] = pd.read_csv(
        CLEANED_DIR / "county_master_clean.csv",
        dtype={'GEOID': str}
    )
    
    # Load EIA electricity cost data
    datasets['eia'] = pd.read_csv(
        CLEANED_DIR / "counties_eia_clean.csv",
        dtype={'GEOID': str}
    )
    
    # Load powerplants data (already aggregated by county)
    datasets['powerplants'] = pd.read_csv(
        CLEANED_DIR / "powerplants_clean.csv",
        dtype={'GEOID': str}
    )
    
    # Load FCC broadband data
    datasets['fcc'] = pd.read_csv(
        CLEANED_DIR / "fcc_clean.csv",
        dtype={'GEOID': str}
    )
    
    # Load Ookla connectivity data
    datasets['ookla'] = pd.read_csv(
        CLEANED_DIR / "ookla_clean.csv",
        dtype={'GEOID': str}
    )
    
    # Load NRI hazard data
    datasets['nri'] = pd.read_csv(
        CLEANED_DIR / "nri_hazard_clean.csv",
        dtype={'GEOID': str}
    )
    
    # Load datacenters data (for label creation)
    datasets['datacenters'] = pd.read_csv(
        CLEANED_DIR / "datacenters_clean.csv",
        dtype={'GEOID': str}
    )
    
    return datasets

def create_label(df_master, df_datacenters):
    """Create label column: 1 if county has a datacenter, 0 otherwise."""
    counties_with_dc = set(df_datacenters['GEOID'].unique())
    df_master['label'] = df_master['GEOID'].isin(counties_with_dc).astype(int)
    return df_master

def merge_datasets(datasets):
    """Merge all datasets into a master dataset."""
    # Start with county master as base
    df_master = datasets['county_master'].copy()
    
    # Create label first (before merging datacenters)
    df_master = create_label(df_master, datasets['datacenters'])
    
    # Merge EIA electricity cost data
    df_master = df_master.merge(
        datasets['eia'][['GEOID', 'electricity_cost_cents_per_kwh']],
        on='GEOID',
        how='left'
    )
    
    # Merge powerplants data
    df_master = df_master.merge(
        datasets['powerplants'][['GEOID', 'total_capacity_mw', 'co2_intensity_lb_per_mwh', 'renewable_share']],
        on='GEOID',
        how='left'
    )
    
    # Merge FCC broadband data
    df_master = df_master.merge(
        datasets['fcc'][['GEOID', 'Fiber_1000_100_cov', 'Fiber_100_20_cov']],
        on='GEOID',
        how='left'
    )
    
    # Merge Ookla connectivity data
    df_master = df_master.merge(
        datasets['ookla'][['GEOID', 'Avg_download_mbps', 'Avg_upload_mbps', 'Avg_latency_ms']],
        on='GEOID',
        how='left'
    )
    
    # Merge NRI hazard data
    df_master = df_master.merge(
        datasets['nri'][['GEOID', 'risk_score', 'eal_score', 'resl_score']],
        on='GEOID',
        how='left'
    )
    
    return df_master

def select_and_rename_columns(df):
    """Select and rename columns according to specification."""
    column_mapping = {
        'GEOID': 'county_fips',
        'county_name': 'county_name',
        'state_abbr': 'state_abbr',
        'label': 'label',
        # Geography
        'latitude_deg': 'latitude_deg',
        'longitude_deg': 'longitude_deg',
        'land_area_km2': 'land_area_km2',
        'population_2019': 'population_2019',
        'population_density_per_km2': 'population_density_per_km2',
        # Climate
        'avg_temp_noaa': 'avg_temp_noaa',
        'altitude_m': 'altitude_m',
        # Economics
        'avg_income': 'avg_income',
        'unemployment_rate_2020': 'unemployment_rate_2020',
        'housing_costs': 'housing_costs',
        'poverty_rate': 'poverty_rate',
        # Energy
        'total_capacity_mw': 'total_capacity_mw',
        'co2_intensity_lb_per_mwh': 'co2_intensity_lb_per_mwh',
        'renewable_share': 'renewable_share',
        'electricity_cost_cents_per_kwh': 'electricity_cost_cents_per_kwh',
        # Connectivity
        'Fiber_1000_100_cov': 'fiber_1000_100_cov',
        'Fiber_100_20_cov': 'fiber_100_20_cov',
        'Avg_download_mbps': 'avg_download_mbps',
        'Avg_upload_mbps': 'avg_upload_mbps',
        'Avg_latency_ms': 'avg_latency_ms',
        # Risk
        'risk_score': 'risk_score',
        'eal_score': 'eal_score',
        'resl_score': 'resl_score',
    }
    
    # Select only the columns we need and rename
    selected_columns = list(column_mapping.keys())
    df_output = df[selected_columns].copy()
    df_output = df_output.rename(columns=column_mapping)
    
    # Reorder columns according to specification
    column_order = [
        # Primary key and identifiers
        'county_fips',
        'county_name',
        'state_abbr',
        'label',
        # Geography
        'latitude_deg',
        'longitude_deg',
        'land_area_km2',
        'population_2019',
        'population_density_per_km2',
        # Climate
        'avg_temp_noaa',
        'altitude_m',
        # Economics
        'avg_income',
        'unemployment_rate_2020',
        'housing_costs',
        'poverty_rate',
        # Energy
        'total_capacity_mw',
        'co2_intensity_lb_per_mwh',
        'renewable_share',
        'electricity_cost_cents_per_kwh',
        # Connectivity
        'fiber_1000_100_cov',
        'fiber_100_20_cov',
        'avg_download_mbps',
        'avg_upload_mbps',
        'avg_latency_ms',
        # Risk
        'risk_score',
        'eal_score',
        'resl_score',
    ]
    
    # Only include columns that exist in the dataframe
    column_order = [col for col in column_order if col in df_output.columns]
    
    return df_output[column_order]

def cast_numeric_types(df):
    """Cast numeric columns to appropriate data types for ML safety."""
    # Define type mappings for each column
    type_mapping = {
        # String columns
        'county_fips': str,
        'county_name': str,
        'state_abbr': str,
        # Integer columns
        'label': int,
        # Float columns
        'latitude_deg': float,
        'longitude_deg': float,
        'land_area_km2': float,
        'population_2019': float,
        'population_density_per_km2': float,
        'avg_temp_noaa': float,
        'altitude_m': float,
        'avg_income': float,
        'unemployment_rate_2020': float,
        'housing_costs': float,
        'poverty_rate': float,
        'total_capacity_mw': float,
        'co2_intensity_lb_per_mwh': float,
        'renewable_share': float,
        'electricity_cost_cents_per_kwh': float,
        'fiber_1000_100_cov': float,
        'fiber_100_20_cov': float,
        'avg_download_mbps': float,
        'avg_upload_mbps': float,
        'avg_latency_ms': float,
        'risk_score': float,
        'eal_score': float,
        'resl_score': float,
    }
    
    df_typed = df.copy()
    
    # Cast each column to its specified type
    for col, dtype in type_mapping.items():
        if col in df_typed.columns:
            try:
                if dtype == str:
                    df_typed[col] = df_typed[col].astype(str)
                elif dtype == int:
                    # Label column should always be 0 or 1, so use regular int
                    if col == 'label':
                        df_typed[col] = df_typed[col].astype(int)
                    else:
                        # For other int columns that might have NaN, use nullable int
                        df_typed[col] = pd.to_numeric(df_typed[col], errors='coerce').astype('Int64')
                else:  # float
                    df_typed[col] = pd.to_numeric(df_typed[col], errors='coerce').astype(float)
            except Exception as e:
                print(f"Warning: Could not cast column '{col}' to {dtype}: {e}")
    
    return df_typed

def check_duplicates(df):
    """Check for duplicate counties and warn if found."""
    if len(df) != len(df['county_fips'].unique()):
        duplicate_count = len(df) - len(df['county_fips'].unique())
        print(f"\nWARNING: Duplicate counties detected!")
        print(f"Found {duplicate_count} duplicate rows based on county_fips")
        
        # Show which counties are duplicated
        duplicate_geoids = df[df.duplicated(subset=['county_fips'], keep=False)]['county_fips'].unique()
        print(f"Duplicated county_fips: {sorted(duplicate_geoids)[:10]}...")  # Show first 10
        return True
    return False

def handle_missing_values(df):
    """
    Handle missing values using domain-knowledge-based imputation strategies.
    
    Strategy by feature type:
    
    1. Powerplant/Energy Data (~81% missing):
       - Counties without powerplants should have 0 capacity/generation
       - Fill: total_capacity_mw = 0, co2_intensity_lb_per_mwh = 0, renewable_share = 0
       - Rationale: "No generation in this county" is a meaningful feature
    
    2. Ookla Connectivity (~0.3% missing):
       - Rural counties may lack Speedtest samples
       - Fill: State median for avg_download_mbps, avg_upload_mbps, avg_latency_ms
       - Rationale: State-level aggregation accounts for regional infrastructure
    
    3. Electricity Cost (~0.3% missing):
       - Likely territories or matching failures
       - Fill: National median
       - Rationale: Electricity costs are relatively consistent within country
    
    4. Unemployment Rate (~0.2% missing):
       - Outdated County Master input
       - Fill: State median
       - Rationale: Employment varies by state economic conditions
    
    5. Fiber Coverage (~0.06% missing):
       - FCC suppresses data in very small counties
       - Fill: 0 (no service reported)
       - Rationale: Missing generally signals no service
    
    6. NRI Risk Scores (~0.06% missing):
       - Dissolved/renamed counties missing from FEMA dataset
       - Fill: National median
       - Rationale: Risk scores are comparable across regions
    
    7. Poverty Rate (<0.1% missing):
       - Very rare, likely data entry issue
       - Fill: State median
       - Rationale: Poverty correlates with state-level economic conditions
    
    Args:
        df: DataFrame with potential missing values
    
    Returns:
        DataFrame with missing values filled according to domain knowledge
    """
    df_handled = df.copy()
    
    print("  Applying domain-knowledge-based imputation strategies...")
    
    # 1. Powerplant/Energy Data: Fill with 0 (no powerplant = 0 capacity)
    energy_cols = ['total_capacity_mw', 'co2_intensity_lb_per_mwh', 'renewable_share']
    for col in energy_cols:
        if col in df_handled.columns:
            missing_before = df_handled[col].isnull().sum()
            df_handled[col] = df_handled[col].fillna(0.0)
            if missing_before > 0:
                print(f"    ✓ Filled {missing_before} missing values in '{col}' with 0 (no powerplant)")
    
    # 2. Ookla Connectivity: Fill with state median
    ookla_cols = ['avg_download_mbps', 'avg_upload_mbps', 'avg_latency_ms']
    for col in ookla_cols:
        if col in df_handled.columns and 'state_abbr' in df_handled.columns:
            missing_before = df_handled[col].isnull().sum()
            if missing_before > 0:
                # Fill with state median, handling empty groups
                df_handled[col] = df_handled.groupby('state_abbr')[col].transform(
                    lambda x: x.fillna(x.median() if not x.isna().all() else pd.NA)
                )
                # If state median is also NaN, use national median
                national_median = df_handled[col].median()
                if pd.notna(national_median):
                    df_handled[col] = df_handled[col].fillna(national_median)
                print(f"    ✓ Filled {missing_before} missing values in '{col}' with state/national median")
    
    # 3. Electricity Cost: Fill with national median
    if 'electricity_cost_cents_per_kwh' in df_handled.columns:
        missing_before = df_handled['electricity_cost_cents_per_kwh'].isnull().sum()
        if missing_before > 0:
            df_handled['electricity_cost_cents_per_kwh'] = df_handled['electricity_cost_cents_per_kwh'].fillna(
                df_handled['electricity_cost_cents_per_kwh'].median()
            )
            print(f"    ✓ Filled {missing_before} missing values in 'electricity_cost_cents_per_kwh' with national median")
    
    # 4. Unemployment Rate: Fill with state median
    if 'unemployment_rate_2020' in df_handled.columns and 'state_abbr' in df_handled.columns:
        missing_before = df_handled['unemployment_rate_2020'].isnull().sum()
        if missing_before > 0:
            # Fill with state median, handling empty groups
            df_handled['unemployment_rate_2020'] = df_handled.groupby('state_abbr')['unemployment_rate_2020'].transform(
                lambda x: x.fillna(x.median() if not x.isna().all() else pd.NA)
            )
            # If state median is also NaN, use national median
            national_median = df_handled['unemployment_rate_2020'].median()
            if pd.notna(national_median):
                df_handled['unemployment_rate_2020'] = df_handled['unemployment_rate_2020'].fillna(national_median)
            print(f"    ✓ Filled {missing_before} missing values in 'unemployment_rate_2020' with state/national median")
    
    # 5. Fiber Coverage: Fill with 0 (no service reported)
    fiber_cols = ['fiber_1000_100_cov', 'fiber_100_20_cov']
    for col in fiber_cols:
        if col in df_handled.columns:
            missing_before = df_handled[col].isnull().sum()
            if missing_before > 0:
                df_handled[col] = df_handled[col].fillna(0.0)
                print(f"    ✓ Filled {missing_before} missing values in '{col}' with 0 (no service)")
    
    # 6. NRI Risk Scores: Fill with national median
    nri_cols = ['risk_score', 'eal_score', 'resl_score']
    for col in nri_cols:
        if col in df_handled.columns:
            missing_before = df_handled[col].isnull().sum()
            if missing_before > 0:
                df_handled[col] = df_handled[col].fillna(df_handled[col].median())
                print(f"    ✓ Filled {missing_before} missing values in '{col}' with national median")
    
    # 7. Poverty Rate: Fill with state median
    if 'poverty_rate' in df_handled.columns and 'state_abbr' in df_handled.columns:
        missing_before = df_handled['poverty_rate'].isnull().sum()
        if missing_before > 0:
            # Fill with state median, handling empty groups
            df_handled['poverty_rate'] = df_handled.groupby('state_abbr')['poverty_rate'].transform(
                lambda x: x.fillna(x.median() if not x.isna().all() else pd.NA)
            )
            # If state median is also NaN, use national median
            national_median = df_handled['poverty_rate'].median()
            if pd.notna(national_median):
                df_handled['poverty_rate'] = df_handled['poverty_rate'].fillna(national_median)
            print(f"    ✓ Filled {missing_before} missing values in 'poverty_rate' with state/national median")
    
    return df_handled

def main():
    """Main function to execute the merge process."""
    print("Loading datasets...")
    datasets = load_datasets()
    
    print(f"Loaded {len(datasets['county_master'])} counties from master dataset")
    
    print("Merging datasets...")
    df_merged = merge_datasets(datasets)
    
    print(f"Merged dataset has {len(df_merged)} counties")
    
    print("Selecting and renaming columns...")
    df_final = select_and_rename_columns(df_merged)
    
    # Check for duplicates
    print("\nChecking for duplicate counties...")
    has_duplicates = check_duplicates(df_final)
    if not has_duplicates:
        print("✓ No duplicate counties found")
    
    # Cast numeric types
    print("\nCasting numeric data types...")
    df_final = cast_numeric_types(df_final)
    
    # Display summary statistics BEFORE imputation
    print("\n=== Dataset Summary (Before Imputation) ===")
    print(f"Total counties: {len(df_final)}")
    
    # Label distribution with percentages
    positive_count = df_final['label'].sum()
    negative_count = (df_final['label'] == 0).sum()
    pct_dc = (positive_count / len(df_final)) * 100
    print(f"Counties with datacenters (label=1): {positive_count}")
    print(f"Counties without datacenters (label=0): {negative_count}")
    print(f"Class balance: {pct_dc:.1f}% positive, {100-pct_dc:.1f}% negative")
    
    # Show missing values BEFORE imputation
    print(f"\nMissing values per column (BEFORE imputation):")
    missing_counts_before = df_final.isnull().sum()
    missing_counts_before = missing_counts_before[missing_counts_before > 0].sort_values(ascending=False)
    if len(missing_counts_before) > 0:
        missing_pct_before = (missing_counts_before / len(df_final)) * 100
        missing_df_before = pd.DataFrame({
            'Count': missing_counts_before,
            'Percentage': missing_pct_before
        })
        print(missing_df_before)
    
    # Handle missing values using domain-knowledge-based strategies
    print("\n=== Handling Missing Values ===")
    df_final = handle_missing_values(df_final)
    
    # Show missing values AFTER imputation
    print(f"\nMissing values per column (AFTER imputation):")
    missing_counts_after = df_final.isnull().sum()
    missing_counts_after = missing_counts_after[missing_counts_after > 0].sort_values(ascending=False)
    if len(missing_counts_after) > 0:
        missing_pct_after = (missing_counts_after / len(df_final)) * 100
        missing_df_after = pd.DataFrame({
            'Count': missing_counts_after,
            'Percentage': missing_pct_after
        })
        print(missing_df_after)
        print("\n⚠️  WARNING: Some missing values remain after imputation.")
        print("   This may occur if all values in a column are missing or state medians unavailable.")
    else:
        print("✓ All missing values have been imputed!")
    
    # Save to CSV
    print(f"\nSaving merged dataset to {OUTPUT_PATH}...")
    df_final.to_csv(OUTPUT_PATH, index=False)
    print(f"Successfully saved {len(df_final)} counties to {OUTPUT_PATH}")
    
    return df_final

if __name__ == "__main__":
    df_final = main()

