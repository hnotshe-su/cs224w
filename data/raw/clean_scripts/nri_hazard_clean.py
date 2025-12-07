import pandas as pd
import numpy as np
from pathlib import Path

# ---- 1. Load raw NRI hazard dataset ----
# Anchor relative path to script's location
raw_path = (Path(__file__).parent / "../datasets/nri_hazard.csv").resolve()
df = pd.read_csv(raw_path)

# ---- 2. Initialize clean feature frame ----
feat = pd.DataFrame()

# ----- IDs / basic info -----
# Use STCOFIPS as the identifier (5-digit state+county FIPS code)
feat["GEOID"] = df["STCOFIPS"].astype(str).str.zfill(5)

# Optional: keep county and state names for reference
feat["county_name"] = df["COUNTY"]
feat["state_abbr"] = df["STATEABBRV"]

# ---- 3. Extract hazard risk features ----
# RISK_SCORE: Overall hazard risk
feat["risk_score"] = pd.to_numeric(df["RISK_SCORE"], errors='coerce')

# EAL_SCORE: Expected annual financial loss from disasters
feat["eal_score"] = pd.to_numeric(df["EAL_SCORE"], errors='coerce')

# RESL_SCORE: County's ability to recover (critical for uptime)
feat["resl_score"] = pd.to_numeric(df["RESL_SCORE"], errors='coerce')

# ---- 4. Save clean feature table ----
# Anchor relative path to script's location
out_path = (Path(__file__).parent / "../../processed/cleaned_datasets/nri_hazard_clean.csv").resolve()
out_path.parent.mkdir(parents=True, exist_ok=True)  # Ensure output directory exists
feat.to_csv(out_path, index=False)
print(f"✓ Saved {len(feat)} rows to {out_path}")
print(f"\nFeature summary:")
print(feat[['risk_score', 'eal_score', 'resl_score']].describe())

