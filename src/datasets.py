"""Dataset loading and graph construction utilities."""

from pathlib import Path
from typing import Optional, Tuple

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
) -> tuple[Data, set[str]]:
    """
    Convenience wrapper: load features, build adjacency from raw county file, and
    return a PyG Data object along with any missing FIPS codes that were skipped.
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
    node_features = features.drop(columns=[target_column])

    graph = build_graph_from_adjacency(node_features, adjacency_matrix)
    graph.y = targets
    return graph, missing_fips
