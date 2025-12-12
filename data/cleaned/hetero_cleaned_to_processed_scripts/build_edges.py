"""
build_edges.py

Build edge indices and node mappings for heterogeneous graph.

Creates:
- Node ID mappings (raw IDs -> contiguous indices 0, 1, 2, ...)
- Edge index arrays for each edge type
- Saves to model/hetero/graph_edges.npz and node_mappings.json
"""

import json
import numpy as np
import pandas as pd
from pathlib import Path
from scipy.sparse import coo_matrix

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
EXPERIMENTS_DIR = BASE_DIR.parent.parent.parent / "experiments" / "Heterogeneous_RGCN_Training"
DATA_DIR = EXPERIMENTS_DIR / "processed_data" / "Data"
RAW_DIR = BASE_DIR.parent.parent / "raw"

# Input files
COUNTY_CSV = DATA_DIR / "county_features_normalized.csv"
DATACENTER_CSV = DATA_DIR / "datacenter_features_normalized.csv"
POWERPLANT_CSV = DATA_DIR / "powerplant_features_normalized.csv"
ADJACENCY_TXT = RAW_DIR / "county_adjacency_raw.txt"

# Output files
OUTPUT_DIR = EXPERIMENTS_DIR / "processed_data" / "Models"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
EDGES_NPZ = OUTPUT_DIR / "graph_edges.npz"
MAPPINGS_JSON = OUTPUT_DIR / "node_mappings.json"

# ---------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------
print("=" * 80)
print("Building Heterogeneous Graph Edges")
print("=" * 80)

print(f"\nLoading county data from: {COUNTY_CSV}")
counties = pd.read_csv(COUNTY_CSV, dtype={"GEOID": str})
counties["GEOID"] = counties["GEOID"].astype(str).str.zfill(5)
print(f"  Loaded {len(counties)} counties")

print(f"\nLoading datacenter data from: {DATACENTER_CSV}")
datacenters = pd.read_csv(DATACENTER_CSV, dtype={"GEOID": str, "datacenter_uid": str})
datacenters["GEOID"] = datacenters["GEOID"].astype(str).str.zfill(5)
print(f"  Loaded {len(datacenters)} datacenters")

print(f"\nLoading powerplant data from: {POWERPLANT_CSV}")
powerplants = pd.read_csv(POWERPLANT_CSV, dtype={"GEOID": str, "oris_code": str})
powerplants["GEOID"] = powerplants["GEOID"].astype(str).str.zfill(5)
# Handle oris_code - convert to string if needed
powerplants["oris_code"] = powerplants["oris_code"].astype(str)
print(f"  Loaded {len(powerplants)} powerplants")

print(f"\nLoading county adjacency from: {ADJACENCY_TXT}")
adjacency_df = pd.read_csv(ADJACENCY_TXT, sep="|")
# Handle GEOIDs: they might be read as floats (e.g., 1001.0), so convert properly
def normalize_geoid(geoid):
    """Normalize GEOID to 5-digit string."""
    # If it's numeric, convert to int first to remove decimals, then to string
    try:
        geoid_int = int(float(str(geoid)))
        return str(geoid_int).zfill(5)
    except (ValueError, TypeError):
        # If conversion fails, just use as string and zfill
        return str(geoid).replace(".0", "").zfill(5)

adjacency_df["County GEOID"] = adjacency_df["County GEOID"].apply(normalize_geoid)
adjacency_df["Neighbor GEOID"] = adjacency_df["Neighbor GEOID"].apply(normalize_geoid)
print(f"  Loaded {len(adjacency_df)} adjacency pairs")

# ---------------------------------------------------------------------
# Create node ID mappings
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Creating Node ID Mappings")
print("=" * 80)

# County mappings: GEOID -> index
county_geoids = sorted(counties["GEOID"].unique())
county_id_to_idx = {geoid: idx for idx, geoid in enumerate(county_geoids)}
county_idx_to_id = {idx: geoid for geoid, idx in county_id_to_idx.items()}
print(f"\nCounties: {len(county_id_to_idx)} nodes")
print(f"  Example mapping: {county_geoids[0]} -> 0")

# Datacenter mappings: datacenter_uid -> index
datacenter_uids = sorted(datacenters["datacenter_uid"].unique())
datacenter_id_to_idx = {uid: idx for idx, uid in enumerate(datacenter_uids)}
datacenter_idx_to_id = {idx: uid for uid, idx in datacenter_id_to_idx.items()}
print(f"\nDatacenters: {len(datacenter_id_to_idx)} nodes")
print(f"  Example mapping: {datacenter_uids[0][:20]}... -> 0")

# Powerplant mappings: oris_code -> index
powerplant_oris_codes = sorted(powerplants["oris_code"].unique())
powerplant_id_to_idx = {oris: idx for idx, oris in enumerate(powerplant_oris_codes)}
powerplant_idx_to_id = {idx: oris for oris, idx in powerplant_id_to_idx.items()}
print(f"\nPowerplants: {len(powerplant_id_to_idx)} nodes")
print(f"  Example mapping: {powerplant_oris_codes[0]} -> 0")

# Store mappings for saving
node_mappings = {
    "county": {
        "id_to_idx": county_id_to_idx,
        "idx_to_id": county_idx_to_id,
        "id_type": "GEOID",
    },
    "datacenter": {
        "id_to_idx": datacenter_id_to_idx,
        "idx_to_id": datacenter_idx_to_id,
        "id_type": "datacenter_uid",
    },
    "powerplant": {
        "id_to_idx": powerplant_id_to_idx,
        "idx_to_id": powerplant_idx_to_id,
        "id_type": "oris_code",
    },
}

# ---------------------------------------------------------------------
# Build edge indices
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Building Edge Indices")
print("=" * 80)

# 1. Datacenter -> County edges
print("\n1. Datacenter -> County edges")
datacenter_to_county_edges = []
missing_counties_dc = set()

for _, row in datacenters.iterrows():
    datacenter_idx = datacenter_id_to_idx[row["datacenter_uid"]]
    county_geoid = row["GEOID"].zfill(5)
    
    if county_geoid in county_id_to_idx:
        county_idx = county_id_to_idx[county_geoid]
        datacenter_to_county_edges.append([datacenter_idx, county_idx])
    else:
        missing_counties_dc.add(county_geoid)

if missing_counties_dc:
    print(f"  Warning: {len(missing_counties_dc)} datacenters point to counties not in county CSV")
    print(f"  Example missing counties: {list(missing_counties_dc)[:5]}")

# Ensure we always get a 2D array with shape [2, E], even if E=0
if len(datacenter_to_county_edges) == 0:
    datacenter_to_county_array = np.empty((2, 0), dtype=np.int64)
else:
    datacenter_to_county_array = np.array(datacenter_to_county_edges, dtype=np.int64).T  # Shape [2, E]
print(f"  Created {datacenter_to_county_array.shape[1]} edges")
print(f"  Edge array shape: {datacenter_to_county_array.shape}")

# 2. Powerplant -> County edges
print("\n2. Powerplant -> County edges")
powerplant_to_county_edges = []
missing_counties_pp = set()

for _, row in powerplants.iterrows():
    powerplant_idx = powerplant_id_to_idx[row["oris_code"]]
    county_geoid = row["GEOID"].zfill(5)
    
    if county_geoid in county_id_to_idx:
        county_idx = county_id_to_idx[county_geoid]
        powerplant_to_county_edges.append([powerplant_idx, county_idx])
    else:
        missing_counties_pp.add(county_geoid)

if missing_counties_pp:
    print(f"  Warning: {len(missing_counties_pp)} powerplants point to counties not in county CSV")
    print(f"  Example missing counties: {list(missing_counties_pp)[:5]}")

# Ensure we always get a 2D array with shape [2, E], even if E=0
if len(powerplant_to_county_edges) == 0:
    powerplant_to_county_array = np.empty((2, 0), dtype=np.int64)
else:
    powerplant_to_county_array = np.array(powerplant_to_county_edges, dtype=np.int64).T  # Shape [2, E]
print(f"  Created {powerplant_to_county_array.shape[1]} edges")
print(f"  Edge array shape: {powerplant_to_county_array.shape}")

# 3. County -> County borders (undirected - will be made bidirectional by ToUndirected())
print("\n3. County -> County borders (undirected)")
county_to_county_edges = []
missing_counties_adj = set()

# Remove self-loops
adjacency_df_clean = adjacency_df[
    adjacency_df["County GEOID"] != adjacency_df["Neighbor GEOID"]
].copy()

# Remove duplicates (undirected edges can appear twice)
edge_keys = set()
for _, row in adjacency_df_clean.iterrows():
    # GEOIDs are already normalized to 5-digit strings during loading
    county_geoid = row["County GEOID"]
    neighbor_geoid = row["Neighbor GEOID"]
    
    # Create canonical edge key (sorted pair)
    edge_key = tuple(sorted([county_geoid, neighbor_geoid]))
    
    if edge_key in edge_keys:
        continue
    edge_keys.add(edge_key)
    
    # Check if both counties exist
    if county_geoid not in county_id_to_idx:
        missing_counties_adj.add(county_geoid)
        continue
    if neighbor_geoid not in county_id_to_idx:
        missing_counties_adj.add(neighbor_geoid)
        continue
    
    county_idx = county_id_to_idx[county_geoid]
    neighbor_idx = county_id_to_idx[neighbor_geoid]
    
    # Add edge in one direction only (undirected - ToUndirected() will add reverse)
    # Use canonical ordering (smaller index first) for consistency
    if county_idx < neighbor_idx:
        county_to_county_edges.append([county_idx, neighbor_idx])
    else:
        county_to_county_edges.append([neighbor_idx, county_idx])

if missing_counties_adj:
    print(f"  Warning: {len(missing_counties_adj)} counties in adjacency file not in county CSV")
    print(f"  Example missing counties: {list(missing_counties_adj)[:5]}")

# Ensure we always get a 2D array with shape [2, E], even if E=0
if len(county_to_county_edges) == 0:
    county_to_county_array = np.empty((2, 0), dtype=np.int64)
else:
    county_to_county_array = np.array(county_to_county_edges, dtype=np.int64).T  # Shape [2, E]
print(f"  Created {county_to_county_array.shape[1]} edges (undirected, will be made bidirectional by ToUndirected())")
print(f"  Edge array shape: {county_to_county_array.shape}")

# ---------------------------------------------------------------------
# Save outputs
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Saving Outputs")
print("=" * 80)

# Save edge arrays to .npz
np.savez(
    EDGES_NPZ,
    datacenter_to_county=datacenter_to_county_array,
    powerplant_to_county=powerplant_to_county_array,
    county_to_county=county_to_county_array,
)
print(f"\nSaved edge arrays to: {EDGES_NPZ}")

# Save node mappings to JSON
# Convert to JSON-serializable format (convert sets to lists, ensure all values are basic types)
mappings_json = {
    "county": {
        "id_to_idx": {str(k): int(v) for k, v in node_mappings["county"]["id_to_idx"].items()},
        "id_type": node_mappings["county"]["id_type"],
    },
    "datacenter": {
        "id_to_idx": {str(k): int(v) for k, v in node_mappings["datacenter"]["id_to_idx"].items()},
        "id_type": node_mappings["datacenter"]["id_type"],
    },
    "powerplant": {
        "id_to_idx": {str(k): int(v) for k, v in node_mappings["powerplant"]["id_to_idx"].items()},
        "id_type": node_mappings["powerplant"]["id_type"],
    },
}

with open(MAPPINGS_JSON, "w") as f:
    json.dump(mappings_json, f, indent=2)
print(f"Saved node mappings to: {MAPPINGS_JSON}")

# ---------------------------------------------------------------------
# Print summary statistics
# ---------------------------------------------------------------------
print("\n" + "=" * 80)
print("Summary Statistics")
print("=" * 80)

print("\nNodes:")
print(f"  Counties:     {len(county_id_to_idx):,}")
print(f"  Datacenters:  {len(datacenter_id_to_idx):,}")
print(f"  Powerplants:  {len(powerplant_id_to_idx):,}")
print(f"  Total:        {len(county_id_to_idx) + len(datacenter_id_to_idx) + len(powerplant_id_to_idx):,}")

print("\nEdges:")
print(f"  Datacenter -> County: {datacenter_to_county_array.shape[1]:,}")
print(f"  Powerplant -> County: {powerplant_to_county_array.shape[1]:,}")
print(f"  County <-> County:    {county_to_county_array.shape[1]:,}")
print(f"  Total:                {datacenter_to_county_array.shape[1] + powerplant_to_county_array.shape[1] + county_to_county_array.shape[1]:,}")

print("\n" + "=" * 80)
print("✅ Edge construction complete!")
print("=" * 80)
