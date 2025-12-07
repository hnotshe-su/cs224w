import pandas as pd
import numpy as np
from pathlib import Path

# ---------------- 1. Load raw powerplant dataset ----------------

raw_path = (Path(__file__).parent / "../datasets/powerplants.csv").resolve()
df = pd.read_csv(raw_path)

# ---------------- 2. Build GEOID ----------------

# Drop plants with missing FIPS info (offshore / unassigned)
df = df.dropna(subset=["Plant FIPS state code", "Plant FIPS county code"]).copy()

df["state_fips"] = df["Plant FIPS state code"].astype(str).str.zfill(2)
df["GEOID"] = (
    df["Plant FIPS state code"].astype(str).str.zfill(2)
    + df["Plant FIPS county code"].astype(str).str.zfill(3)
)

df["state_abbr"] = df["Plant state abbreviation"]

# ---------------- 3. Per-plant features ----------------

# Nameplate capacity in MW
df["capacity_mw"] = pd.to_numeric(
    df["Plant nameplate capacity (MW)"],
    errors="coerce",
)

# Plant annual net generation (MWh) — needed for weighting
df["net_gen_mwh"] = pd.to_numeric(
    df["Plant annual net generation (MWh)"],
    errors="coerce",
)

# CO2 intensity (lb/MWh) - from eGRID's total output emission rate
df["co2_intensity_lb_per_mwh"] = pd.to_numeric(
    df["Plant annual CO2 total output emission rate (lb/MWh)"],
    errors="coerce",
)

# Renewable share at plant level (resource mix percent)
renewable_pct = pd.to_numeric(
    df["Plant total renewables generation percent (resource mix)"],
    errors="coerce",
)
df["renewable_share_plant"] = np.where(
    renewable_pct > 1,  # if 0–100, convert to 0–1
    renewable_pct / 100.0,
    renewable_pct,
)

# Renewable generation in MWh (for county-level aggregation)
if "Plant annual total renewables net generation (MWh)" in df.columns:
    df["renewable_gen_mwh"] = pd.to_numeric(
        df["Plant annual total renewables net generation (MWh)"],
        errors="coerce",
    )
else:
    # Fallback: calculate from renewable share and net generation
    df["renewable_gen_mwh"] = df["renewable_share_plant"] * df["net_gen_mwh"]

# Clip any weird negative renewables (pumped storage artifacts, data quirks)
df["renewable_gen_mwh"] = df["renewable_gen_mwh"].clip(lower=0)

# Pre-calculate weighted values for CO2 intensity (CO2 * generation)
# This will be used for proper weighted averaging
df["co2_weighted"] = df["co2_intensity_lb_per_mwh"] * df["net_gen_mwh"]

# ---------------- 4. Aggregate plant → county ----------------

group_cols = ["GEOID", "state_abbr"]

county_energy = df.groupby(group_cols).agg(
    total_capacity_mw = ("capacity_mw", "sum"),
    total_net_gen_mwh = ("net_gen_mwh", "sum"),
    total_renewable_gen_mwh = ("renewable_gen_mwh", "sum"),
    # Sum of (CO2_intensity * generation) for weighted average
    co2_weighted_sum = ("co2_weighted", "sum"),
).reset_index()

# Calculate generation-weighted average CO2 intensity
county_energy["co2_intensity_lb_per_mwh"] = np.where(
    county_energy["total_net_gen_mwh"] > 0,
    county_energy["co2_weighted_sum"] / county_energy["total_net_gen_mwh"],
    np.nan,
)

# Drop the intermediate column
county_energy = county_energy.drop(columns=["co2_weighted_sum"])

# Derived county-level renewable share (from MWh)
county_energy["renewable_share"] = np.where(
    county_energy["total_net_gen_mwh"] > 0,
    county_energy["total_renewable_gen_mwh"] / county_energy["total_net_gen_mwh"],
    np.nan,
)

# ---------------- 5. Data cleaning ----------------

# Clean negative total_net_gen_mwh → set to 0
county_energy["total_net_gen_mwh"] = county_energy["total_net_gen_mwh"].clip(lower=0)

# Recompute renewable_share after cleaning total_net_gen_mwh
county_energy["renewable_share"] = np.where(
    county_energy["total_net_gen_mwh"] > 0,
    county_energy["total_renewable_gen_mwh"] / county_energy["total_net_gen_mwh"],
    np.nan,
)

# Clip renewable_share to [0, 1]
county_energy["renewable_share"] = county_energy["renewable_share"].clip(lower=0, upper=1)

# Cap extreme CO2 intensity outliers (using 99th percentile)
# This handles cases where CO2 intensity might be anomalously high due to data issues
co2_intensity_valid = county_energy["co2_intensity_lb_per_mwh"].dropna()
if len(co2_intensity_valid) > 0:
    co2_99th_percentile = co2_intensity_valid.quantile(0.99)
    # Only cap if there are extreme outliers (above 99th percentile)
    if co2_99th_percentile > 0:
        county_energy["co2_intensity_lb_per_mwh"] = county_energy[
            "co2_intensity_lb_per_mwh"
        ].clip(upper=co2_99th_percentile)

# ---------------- 6. Save clean county-level table ----------------

out_path = (Path(__file__).parent / "../../processed/cleaned_datasets/powerplants_clean.csv").resolve()
out_path.parent.mkdir(parents=True, exist_ok=True)

county_energy.to_csv(out_path, index=False)
print(f"Saved {len(county_energy)} county rows to {out_path}")
print("Columns:", list(county_energy.columns))
