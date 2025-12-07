import pandas as pd
from pathlib import Path

# ---- 1. Load raw broadband dataset ----
# Anchor relative path to script's location
raw_path = (Path(__file__).parent / "../datasets/fcc_broadband.csv").resolve()
df = pd.read_csv(raw_path, low_memory=False)

# ---- 2. Filter for County-level Fiber Business data ----
# Filter for counties, Fiber technology, and Business (B) only
# NOTE: Business data is used for datacenter optimization (datacenters are commercial facilities)
county_fiber_business = df[
    (df["geography_type"] == "County") & 
    (df["area_data_type"] == "Total") &
    (df["technology"] == "Fiber") &
    (df["biz_res"] == "B")
].copy()

# ---- 3. Extract coverage metrics ----
# Initialize clean feature frame
feat = pd.DataFrame()

# Extract county identifiers
feat["GEOID"] = county_fiber_business["geography_id"].astype(str).str.zfill(5)  # Ensure 5-digit FIPS
feat["county_name"] = county_fiber_business["geography_desc"]
feat["county_name_full"] = county_fiber_business["geography_desc_full"]

# Extract Fiber coverage metrics
feat["Fiber_1000_100_cov"] = county_fiber_business["speed_1000_100"]
feat["Fiber_100_20_cov"] = county_fiber_business["speed_100_20"]

# Add total units for reference
feat["total_units"] = county_fiber_business["total_units"]

# ---- 4. Save clean feature table ----
out_path = (Path(__file__).parent / "../../processed/cleaned_datasets/fcc_clean.csv").resolve()
out_path.parent.mkdir(parents=True, exist_ok=True)
feat.to_csv(out_path, index=False)
print(f"Saved {len(feat)} rows to {out_path}")

