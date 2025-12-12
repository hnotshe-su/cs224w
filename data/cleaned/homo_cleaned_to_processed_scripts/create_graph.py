"""Dataset loading and graph construction utilities."""

import argparse
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch_geometric.data import Data
from torch_geometric.utils import from_scipy_sparse_matrix


def load_county_features(path: Path) -> pd.DataFrame:
    """Load raw county-level features (cost, latency, climate risk, etc.)."""

    if not path.exists():
        raise FileNotFoundError(f"Missing features file: {path}")
    return pd.read_csv(path)


def build_undirected_adjacency(
    adjacency_path: Path,
    fips_order: pd.Series,
    weight_by_length: bool = False,
) -> Tuple[sp.csr_matrix, set[str]]:
    """
    Build an undirected adjacency matrix aligned to the provided county FIPS order.

    Returns the adjacency matrix and a set of FIPS codes found in the adjacency file
    but missing from the provided order (these edges are skipped).
    """

    if not adjacency_path.exists():
        raise FileNotFoundError(f"Missing adjacency file: {adjacency_path}")

    df = pd.read_csv(adjacency_path, sep="|")

    # Make edges bordering counties
    edges = df[["County GEOID", "Neighbor GEOID", "Length"]].rename(
        columns={"County GEOID": "u", "Neighbor GEOID": "v", "Length": "length"}
    )

    # Drop self-loops and deduplicate undirected edges.
    edges = edges[edges.u != edges.v].copy()
    # Edge key columns where each undirected edge appears only once
    edges["edge_key"] = edges.apply(lambda r: tuple(sorted((r.u, r.v))), axis=1)
    edges = edges.drop_duplicates("edge_key")

    # Maps FIPS to row/column indices in the adjacency matrix
    fips_to_idx = {str(fips).zfill(5): idx for idx, fips in enumerate(fips_order)}
    rows, cols, data = [], [], []

    # Track any FIPS codes in the adjacency file that are missing from the features
    missing_fips: set[str] = set()

    # Iterate over each edge in dataframe and populate adjacency matrix entries
    for _, row in edges.iterrows():
        # Convert to int first to handle float values (e.g., 1021.0 -> 1021)
        # Skip NaN values
        if pd.isna(row.u) or pd.isna(row.v):
            continue
        try:
            u = str(int(row.u)).zfill(5)
            v = str(int(row.v)).zfill(5)
        except (ValueError, TypeError):
            # Skip rows with invalid FIPS codes
            continue
        iu = fips_to_idx.get(u)
        iv = fips_to_idx.get(v)
        if iu is None or iv is None:
            if iu is None:
                missing_fips.add(u)
            if iv is None:
                missing_fips.add(v)
            continue
        weight = float(row.length) if weight_by_length else 1.0
        rows.extend([iu, iv])
        cols.extend([iv, iu])
        data.extend([weight, weight])  # Undirected edges

    size = len(fips_order)
    adjacency = sp.csr_matrix((data, (rows, cols)), shape=(size, size))
    return adjacency, missing_fips


def build_graph_from_adjacency(features: pd.DataFrame, adjacency_matrix) -> Data:
    """Combine tabular features with adjacency information into a PyG graph."""

    if adjacency_matrix.shape[0] != len(features):
        raise ValueError("Adjacency matrix size must match number of regions")

    edge_index, edge_weight = from_scipy_sparse_matrix(adjacency_matrix)
    x = torch.tensor(features.values, dtype=torch.float)
    data = Data(x=x, edge_index=edge_index, edge_weight=edge_weight)
    return data


def prepare_dataset_from_raw(
    features_path: Path,
    adjacency_path: Path,
    target_column: str,
    weight_by_length: bool = False,
) -> tuple[Data, sp.csr_matrix, set[str]]:
    """
    Convenience wrapper: load features, build adjacency from raw county file, and
    return a PyG Data object, adjacency matrix, and any missing FIPS codes that were skipped.
    """

    features = load_county_features(features_path)
    if "county_fips" not in features:
        raise KeyError("Expected a 'county_fips' column to align adjacency data")

    adjacency_matrix, missing_fips = build_undirected_adjacency(
        adjacency_path, features["county_fips"], weight_by_length=weight_by_length
    )

    if target_column not in features:
        raise KeyError(f"Target column '{target_column}' missing from features table")

    targets = torch.tensor(features[target_column].values, dtype=torch.long)
    
    # Drop target column and identifier columns (not features)
    columns_to_drop = [target_column, "county_fips"]
    # Also drop county_name and state_abbr if they exist (identifiers, not features)
    for col in ["county_name", "state_abbr"]:
        if col in features.columns:
            columns_to_drop.append(col)
    
    node_features = features.drop(columns=columns_to_drop)

    graph = build_graph_from_adjacency(node_features, adjacency_matrix)
    graph.y = targets
    return graph, adjacency_matrix, missing_fips


def create_train_val_test_splits(
    num_nodes: int,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    random_seed: int = 42,
) -> dict[str, torch.Tensor]:
    """
    Create train/validation/test splits for node indices.
    
    Returns a dictionary with keys 'train_idx', 'val_idx', 'test_idx'.
    """
    if not np.isclose(train_ratio + val_ratio + test_ratio, 1.0):
        raise ValueError("Split ratios must sum to 1.0")
    
    # Set random seed for reproducibility
    generator = torch.Generator().manual_seed(random_seed)
    
    # Create shuffled indices
    indices = torch.randperm(num_nodes, generator=generator)
    
    # Calculate split points
    train_end = int(train_ratio * num_nodes)
    val_end = train_end + int(val_ratio * num_nodes)
    
    # Split indices
    train_idx = indices[:train_end]
    val_idx = indices[train_end:val_end]
    test_idx = indices[val_end:]
    
    return {
        'train_idx': train_idx,
        'val_idx': val_idx,
        'test_idx': test_idx,
    }


def main():
    """Main function to create graph and save output files."""
    parser = argparse.ArgumentParser(
        description="Create graph from county features and adjacency data"
    )
    parser.add_argument(
        "--features-path",
        type=str,
        default=None,
        help="Path to county features CSV file",
    )
    parser.add_argument(
        "--adjacency-path",
        type=str,
        default=None,
        help="Path to county adjacency file (CSV with | separator)",
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default="label",
        help="Name of the target column in features (default: 'label')",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for saved files (default: experiments/Homogenous_GCN_Training/processed_data/Models)",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.7,
        help="Training set ratio (default: 0.7)",
    )
    parser.add_argument(
        "--val-ratio",
        type=float,
        default=0.15,
        help="Validation set ratio (default: 0.15)",
    )
    parser.add_argument(
        "--test-ratio",
        type=float,
        default=0.15,
        help="Test set ratio (default: 0.15)",
    )
    parser.add_argument(
        "--random-seed",
        type=int,
        default=42,
        help="Random seed for train/val/test split (default: 42)",
    )
    parser.add_argument(
        "--weight-by-length",
        action="store_true",
        help="Weight edges by border length instead of binary adjacency",
    )
    
    args = parser.parse_args()
    
    # Set up default paths
    script_dir = Path(__file__).parent
    if args.features_path is None:
        # Default to processed_data/Data/county_features.csv
        features_path = (
            script_dir.parent.parent.parent
            / "experiments"
            / "Homogenous_GCN_Training"
            / "processed_data"
            / "Data"
            / "county_features.csv"
        )
    else:
        features_path = Path(args.features_path)
    
    if args.adjacency_path is None:
        # Default to data/raw/county_adjacency_raw.txt
        adjacency_path = script_dir.parent.parent.parent / "data" / "raw" / "county_adjacency_raw.txt"
    else:
        adjacency_path = Path(args.adjacency_path)
    
    if args.output_dir is None:
        # Default output directory
        output_dir = (
            script_dir.parent.parent.parent
            / "experiments"
            / "Homogenous_GCN_Training"
            / "processed_data"
            / "Models"
        )
    else:
        output_dir = Path(args.output_dir)
    
    # Create output directory if it doesn't exist
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Loading features from: {features_path}")
    print(f"Loading adjacency from: {adjacency_path}")
    print(f"Output directory: {output_dir}")
    
    # Create graph
    print("\nCreating graph...")
    graph, adjacency_matrix, missing_fips = prepare_dataset_from_raw(
        features_path=features_path,
        adjacency_path=adjacency_path,
        target_column=args.target_column,
        weight_by_length=args.weight_by_length,
    )
    
    if missing_fips:
        print(f"Warning: {len(missing_fips)} FIPS codes in adjacency file were not found in features")
        print(f"  First 10 missing: {list(missing_fips)[:10]}")
    
    print(f"Graph created: {graph.num_nodes} nodes, {graph.num_edges} edges")
    print(f"  Node features: {graph.x.shape}")
    print(f"  Labels: {graph.y.shape}")
    
    # Create train/val/test splits
    print("\nCreating train/val/test splits...")
    split_indices = create_train_val_test_splits(
        num_nodes=graph.num_nodes,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio,
        random_seed=args.random_seed,
    )
    
    print(f"  Train: {len(split_indices['train_idx'])} nodes ({args.train_ratio*100:.1f}%)")
    print(f"  Val:   {len(split_indices['val_idx'])} nodes ({args.val_ratio*100:.1f}%)")
    print(f"  Test:  {len(split_indices['test_idx'])} nodes ({args.test_ratio*100:.1f}%)")
    
    # Add train/val/test masks to graph object
    train_mask = torch.zeros(graph.num_nodes, dtype=torch.bool)
    val_mask = torch.zeros(graph.num_nodes, dtype=torch.bool)
    test_mask = torch.zeros(graph.num_nodes, dtype=torch.bool)
    
    train_mask[split_indices['train_idx']] = True
    val_mask[split_indices['val_idx']] = True
    test_mask[split_indices['test_idx']] = True
    
    graph.train_mask = train_mask
    graph.val_mask = val_mask
    graph.test_mask = test_mask
    
    # Save files
    print("\nSaving files...")
    
    # Save adjacency.npz
    adjacency_path_out = output_dir / "adjacency.npz"
    sp.save_npz(adjacency_path_out, adjacency_matrix)
    print(f"  Saved: {adjacency_path_out}")
    
    # Save county_graph.pt
    graph_path_out = output_dir / "county_graph.pt"
    torch.save(graph, graph_path_out)
    print(f"  Saved: {graph_path_out}")
    
    # Save split_indices.pt
    split_path_out = output_dir / "split_indices.pt"
    torch.save(split_indices, split_path_out)
    print(f"  Saved: {split_path_out}")
    
    print("\nDone!")


if __name__ == "__main__":
    main()
