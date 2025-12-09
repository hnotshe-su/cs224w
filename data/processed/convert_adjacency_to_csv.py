"""
Convert adjacency.npz (sparse matrix) to county_adjacency_edges.csv (edge list).

This script reads the adjacency matrix and the processed dataset to map
matrix indices back to county FIPS codes, then saves as a CSV edge list.
"""

import pandas as pd
import scipy.sparse as sp
from pathlib import Path

# Define paths
BASE_DIR = Path(__file__).parent
ADJACENCY_NPZ = BASE_DIR / "adjacency.npz"
PROCESSED_DATASET = BASE_DIR / "unaugmented_county_dataset.csv"
OUTPUT_CSV = BASE_DIR / "county_adjacency_edges.csv"

def main():
    # Load adjacency matrix
    print(f"Loading adjacency matrix from {ADJACENCY_NPZ}...")
    adjacency = sp.load_npz(ADJACENCY_NPZ)
    print(f"Adjacency matrix shape: {adjacency.shape}")
    
    # Load processed dataset to get FIPS order
    print(f"Loading processed dataset from {PROCESSED_DATASET}...")
    df = pd.read_csv(PROCESSED_DATASET, dtype={'county_fips': str})
    fips_list = df['county_fips'].tolist()
    print(f"Found {len(fips_list)} counties in processed dataset")
    
    # Verify the dimensions match
    if adjacency.shape[0] != len(fips_list):
        raise ValueError(
            f"Adjacency matrix size ({adjacency.shape[0]}) does not match "
            f"number of counties ({len(fips_list)})"
        )
    
    # Convert sparse matrix to COO format to get edge list
    adjacency_coo = adjacency.tocoo()
    
    # Get edges (only upper triangle to avoid duplicates since it's undirected)
    edges = []
    for i, j, weight in zip(adjacency_coo.row, adjacency_coo.col, adjacency_coo.data):
        # Only keep upper triangle (i < j) to get unique undirected edges
        if i < j:
            county_u = fips_list[i]
            county_v = fips_list[j]
            edges.append({
                'county_fips_u': county_u,
                'county_fips_v': county_v,
                'weight': weight
            })
    
    # Create DataFrame
    edges_df = pd.DataFrame(edges)
    print(f"Created edge list with {len(edges_df)} edges")
    
    # Save to CSV
    edges_df.to_csv(OUTPUT_CSV, index=False)
    print(f"✅ Saved edge list to {OUTPUT_CSV}")
    
    # Print summary
    print(f"\nSummary:")
    print(f"  - Number of edges: {len(edges_df)}")
    print(f"  - Average weight: {edges_df['weight'].mean():.4f}")
    print(f"  - Min weight: {edges_df['weight'].min():.4f}")
    print(f"  - Max weight: {edges_df['weight'].max():.4f}")

if __name__ == "__main__":
    main()

