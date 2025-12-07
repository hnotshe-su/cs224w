import pandas as pd
import numpy as np
from pathlib import Path

# ---- 1. Load raw county dataset ----
# Anchor relative path to script's location
raw_path = (Path(__file__).parent / "../datasets/counties_master.csv").resolve()
df = pd.read_csv(raw_path)

# ---- 2. Initialize clean feature frame ----
feat = pd.DataFrame()

# ----- IDs / basic info -----
feat["GEOID"] = df["fips"].astype(str).str.zfill(5)
feat["county_name"] = df["name"]
feat["state_abbr"] = df["state"]

# ---- 3. Geography / land ----
feat["land_area_km2"] = df["land_area (km^2)"]
feat["land_area_sqm"] = df["land_area (km^2)"] * 1_000_000.0

feat["latitude_deg"] = df["latitude (deg)"]
feat["longitude_deg"] = df["longitude (deg)"]

# ---- 4. Climate / environment (NOAA) ----
# Annual-ish temp and altitude are enough for now
feat["avg_temp_noaa"] = df["noaa/temp"]          # typically in °F or °C depending on source
feat["altitude_m"] = df["noaa/altitude"]

# If you want seasonal variation later, you can also pull:
# feat["temp_jan"] = df["noaa/temp-jan"]
# feat["temp_jul"] = df["noaa/temp-jul"]

# ---- 5. Population & density ----
# Use most recent population as "current"
feat["population_2019"] = df["population/2019"]

# Avoid division by zero
feat["population_density_per_km2"] = (
    feat["population_2019"] / feat["land_area_km2"].replace({0: np.nan})
)

# ---- 6. Economic: income, poverty, housing cost ----
feat["avg_income"] = df["avg_income"]                 # average income
feat["poverty_rate"] = df["poverty-rate"]            # %
feat["housing_costs"] = df["cost-of-living/housing_costs"]  # annual housing costs

# ---- 7. Labor market: unemployment ----
# Use 2020 BLS snapshot (you could switch to another year if you prefer)
labor_2020 = df["bls/2020/labor_force"]
unemp_2020 = df["bls/2020/unemployed"]

# Guard against divide-by-zero and missing
feat["unemployment_rate_2020"] = np.where(
    labor_2020 > 0,
    unemp_2020 / labor_2020,
    np.nan,
)

# (Optional) keep the raw counts if useful for analysis
# feat["labor_force_2020"] = labor_2020
# feat["unemployed_2020"] = unemp_2020

# ---- 8. Optional “nice to have” features (commented out for minimality) ----
# Health / quality-of-life proxies (could matter for workforce / permitting)
# feat["life_expectancy"] = df["life-expectancy"]
# feat["violent_crime_rate"] = df["health/Violent Crime Rate"]
# feat["pm25"] = df["health/Average Daily PM2.5"]

# Education mix (if you want a human capital proxy)
# feat["edu_less_hs"] = df["edu/less-than-high-school"]
# feat["edu_bachelors_plus"] = df["edu/bachelors+"]

# ---- 9. Save clean feature table ----
# Anchor relative path to script's location
out_path = (Path(__file__).parent / "../../processed/cleaned_datasets/county_master_clean.csv").resolve()
out_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
feat.to_csv(out_path, index=False)
print(f"Saved {len(feat)} rows to {out_path}")
