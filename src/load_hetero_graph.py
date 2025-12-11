"""
load_hetero_graph.py

Load heterogeneous graph data and construct PyTorch Geometric HeteroData object.

Loads edges and features created by build_edges.py and build_features.py,
constructs a HeteroData object, and applies ToUndirected transform.
"""

import json
import numpy as np
import torch
import warnings
from pathlib import Path
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected
import matplotlib.pyplot as plt
import networkx as nx
from collections import defaultdict

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).parent.parent

# Input files (files are saved to data/model/hetero by build_edges.py)
MODEL_DIR = BASE_DIR / "data" / "model" / "hetero"
EDGES_NPZ = MODEL_DIR / "graph_edges.npz"
FEATURES_DIR = MODEL_DIR / "features"
COUNTY_FEATURES_NPY = FEATURES_DIR / "county_features.npy"
DATACENTER_FEATURES_NPY = FEATURES_DIR / "datacenter_features.npy"
POWERPLANT_FEATURES_NPY = FEATURES_DIR / "powerplant_features.npy"
HETERO_GRAPH_PT = MODEL_DIR / "hetero_graph.pt"

# Split indices from homogeneous graph (shared across both graph types)
HOMOGENEOUS_MODEL_DIR = BASE_DIR / "data" / "model" / "homogeneous"
SPLIT_INDICES_PT = HOMOGENEOUS_MODEL_DIR / "split_indices.pt"

# Heterograph splits
HETERO_SPLITS_PT = MODEL_DIR / "hetero_splits.pt"

# ---------------------------------------------------------------------
# Load function for use in other scripts
# ---------------------------------------------------------------------
def load_hetero_graph(
    use_cached: bool = True,
    cache_path: Path = HETERO_GRAPH_PT,
    edges_npz: Path = EDGES_NPZ,
    county_features_npy: Path = COUNTY_FEATURES_NPY,
    datacenter_features_npy: Path = DATACENTER_FEATURES_NPY,
    powerplant_features_npy: Path = POWERPLANT_FEATURES_NPY,
    apply_undirected: bool = True,
) -> HeteroData:
    """
    Load heterogeneous graph and construct HeteroData object.
    
    Args:
        use_cached: Whether to use cached .pt file if available
        cache_path: Path to cached graph .pt file
        edges_npz: Path to graph_edges.npz file
        county_features_npy: Path to county features .npy file
        datacenter_features_npy: Path to datacenter features .npy file
        powerplant_features_npy: Path to powerplant features .npy file
        apply_undirected: Whether to apply ToUndirected transform
    
    Returns:
        HeteroData object with nodes and edges
    """
    # Try to load cached version first
    if use_cached and cache_path.exists():
        print(f"Loading cached graph from: {cache_path}")
        return torch.load(cache_path, map_location="cpu")
    
    # Otherwise build from scratch
    print("Building graph from .npz and .npy files...")
    
    # Load edges
    edges_data = np.load(edges_npz)
    datacenter_to_county = edges_data["datacenter_to_county"]
    powerplant_to_county = edges_data["powerplant_to_county"]
    county_to_county = edges_data["county_to_county"]
    
    # Load features
    county_features = np.load(county_features_npy)
    datacenter_features = np.load(datacenter_features_npy)
    powerplant_features = np.load(powerplant_features_npy)
    
    # Convert to torch tensors
    data = HeteroData()
    data["county"].x = torch.from_numpy(county_features).float()
    data["datacenter"].x = torch.from_numpy(datacenter_features).float()
    data["powerplant"].x = torch.from_numpy(powerplant_features).float()
    
    # Add edge indices
    data["datacenter", "located_in", "county"].edge_index = torch.from_numpy(datacenter_to_county).long()
    data["powerplant", "located_in", "county"].edge_index = torch.from_numpy(powerplant_to_county).long()
    data["county", "borders", "county"].edge_index = torch.from_numpy(county_to_county).long()
    
    # Apply ToUndirected if requested
    if apply_undirected:
        transform = ToUndirected()
        data = transform(data)
    
    # Cache for next time
    if use_cached:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(data, cache_path)
        print(f"Cached graph to: {cache_path}")
    
    return data


# ---------------------------------------------------------------------
# Edge splitting function for heterograph
# ---------------------------------------------------------------------
def split_edges_by_county_idx(
    data: HeteroData,
    split_indices_path: str | Path = None,
    edge_type: tuple = ('datacenter', 'located_in', 'county'),
    rev_edge_type: tuple = ('county', 'rev_located_in', 'datacenter'),
    neg_sampling_ratio: float = 1.0,
):
    """
    Split edges based on pre-defined county index splits for link prediction.
    
    .. deprecated:: 
        This function uses an inductive split that causes test counties to never
        appear as datacenter destinations during training. Use `split_edges_transductive()`
        for transductive link prediction instead.
    
    This function is designed for link prediction on Datacenter--located_in-->county edges.
    Edge assignment is based SOLELY on the county endpoint's membership in train/val/test splits.
    For each existing (datacenter, county) edge:
        - If county in train_counties → train edge
        - If county in val_counties → val edge
        - If county in test_counties → test edge
    
    Message Passing Graph (for RGCN encoder):
        - Includes ALL nodes: counties, datacenters, powerplants
        - Includes ALL relations EXCEPT the target relation:
            * powerplant--located_in-->county: FULLY INTACT (all edges preserved)
            * county--borders-->county: FULLY INTACT (all edges preserved)
        - For target relation (datacenter--located_in-->county):
            * ONLY train edges are included in edge_index for message passing
            * Val and test edges are EXCLUDED from message passing to prevent leakage
        - This matches the transductive node classification setting: test nodes/context
          remain in the graph, but test edges of the target relation are hidden.
    
    Supervision Edges:
        - train_data: supervise on train edges (positives + negatives)
        - val_data: supervise on val edges (positives + negatives) - these edges are NOT
          in the message passing graph
        - test_data: supervise on test edges (positives + negatives) - these edges are NOT
          in the message passing graph
    
    Args:
        data: HeteroData object with the graph
        split_indices_path: Path to split_indices.pt (defaults to homogeneous split_indices.pt)
        edge_type: Edge type to split for link prediction. Default is ('datacenter', 'located_in', 'county')
        rev_edge_type: Reverse edge type (if exists in data after ToUndirected transform)
        neg_sampling_ratio: Number of negative samples per positive edge
    
    Returns:
        train_data, val_data, test_data: Three HeteroData objects where:
            - train_data: message pass on train edges, supervise on train edges
            - val_data: message pass on train edges, supervise on val edges (unseen counties)
            - test_data: message pass on train edges, supervise on test edges (unseen counties)
            
        Each split data has:
            - edge_index: message passing edges (train edges only for val/test)
            - edge_label_index: supervision edges (positives + negatives)
            - edge_label: labels (1 for positive, 0 for negative)
            - All other edge types preserved unchanged from original data
    """
    warnings.warn(
        "split_edges_by_county_idx is deprecated. Use split_edges_transductive() "
        "for transductive link prediction.",
        DeprecationWarning,
        stacklevel=2
    )
    # Use default path if not provided
    if split_indices_path is None:
        split_indices_path = SPLIT_INDICES_PT
    
    # Convert to Path if string
    if isinstance(split_indices_path, str):
        split_indices_path = Path(split_indices_path)
    
    # Validate split_indices_path exists
    if not split_indices_path.exists():
        raise FileNotFoundError(f"Split indices file not found: {split_indices_path}")
    
    # Validate edge types exist in data
    if edge_type not in data.edge_types:
        raise ValueError(f"Edge type {edge_type} not found in data. Available types: {data.edge_types}")
    
    print(f"Link prediction target: {edge_type}")
    print(f"  Total edges: {data[edge_type].edge_index.shape[1]}")
    
    # Load county splits (indices)
    splits = torch.load(split_indices_path, weights_only=False)
    train_county_idx = set(splits['train_idx'].tolist())
    val_county_idx = set(splits['val_idx'].tolist())
    test_county_idx = set(splits['test_idx'].tolist())
    
    print(f"County splits: train={len(train_county_idx)}, val={len(val_county_idx)}, test={len(test_county_idx)}")
    
    # Get DC -> county edges
    edge_index = data[edge_type].edge_index
    dc_indices = edge_index[0]
    county_indices = edge_index[1]
    
    # Split edges based SOLELY on county endpoint membership
    # Each edge (dc_id, county_id) is assigned to exactly one split based on county_id:
    #   - If county_id in train_counties → train edge
    #   - If county_id in val_counties → val edge
    #   - If county_id in test_counties → test edge
    # This vectorized approach creates boolean masks for each split
    train_mask = torch.tensor([idx.item() in train_county_idx for idx in county_indices])
    val_mask = torch.tensor([idx.item() in val_county_idx for idx in county_indices])
    test_mask = torch.tensor([idx.item() in test_county_idx for idx in county_indices])
    
    print(f"Edge splits: train={train_mask.sum().item()}, val={val_mask.sum().item()}, test={test_mask.sum().item()}")
    print(f"  (Edges are split based on target county membership)")
    
    # Extract edges per split
    train_edges = edge_index[:, train_mask]
    val_edges = edge_index[:, val_mask]
    test_edges = edge_index[:, test_mask]
    
    # Build a set of all existing (dc, county) pairs to avoid sampling them as negatives
    all_edges_set = set()
    for i in range(edge_index.shape[1]):
        dc_idx = edge_index[0, i].item()
        co_idx = edge_index[1, i].item()
        all_edges_set.add((dc_idx, co_idx))
    
    # Get all county indices in the graph (for fallback when split counties are all connected)
    all_county_indices = set(range(data['county'].x.shape[0]))
    
    # Negative sampling function
    def sample_negatives(pos_edges, valid_county_idx, ratio, existing_edges_set):
        num_pos = pos_edges.shape[1]
        if num_pos == 0:
            # Return empty tensor if no positive edges
            return torch.empty((2, 0), dtype=torch.long)
        
        num_neg = int(num_pos * ratio)
        if num_neg == 0:
            return torch.empty((2, 0), dtype=torch.long)
        
        # Reuse datacenter indices from positive edges
        neg_dc = pos_edges[0].repeat((int(ratio) + 1))[:num_neg]
        
        # Sample random counties from the valid split, ensuring we don't sample existing edges
        valid_counties = torch.tensor(list(valid_county_idx))
        if len(valid_counties) == 0:
            raise ValueError("No valid counties available for negative sampling")
        
        neg_edges_list = []
        skipped_count = 0
        for dc_idx in neg_dc:
            dc_idx_val = dc_idx.item()
            # Get counties this datacenter is already connected to
            dc_connected_counties = {co for (dc, co) in existing_edges_set if dc == dc_idx_val}
            
            # Get valid counties for negative sampling (in split and not already connected)
            candidate_counties = [co.item() for co in valid_counties 
                                 if co.item() not in dc_connected_counties]
            
            if len(candidate_counties) == 0:
                # If datacenter is connected to all counties in the split, 
                # sample from counties outside the split (but still not connected)
                all_candidate_counties = [co for co in all_county_indices 
                                         if co not in dc_connected_counties]
                if len(all_candidate_counties) == 0:
                    # This datacenter is connected to ALL counties - skip it
                    skipped_count += 1
                    continue
                candidate_counties = all_candidate_counties
            
            # Sample a random county from candidates
            sampled_county = candidate_counties[torch.randint(len(candidate_counties), (1,)).item()]
            neg_edges_list.append((dc_idx_val, sampled_county))
        
        if skipped_count > 0:
            print(f"  Warning: Skipped {skipped_count} negative samples (datacenters connected to all counties)")
        
        # Convert to tensor
        if len(neg_edges_list) == 0:
            return torch.empty((2, 0), dtype=torch.long)
        
        neg_dc_tensor = torch.tensor([dc for dc, _ in neg_edges_list], dtype=torch.long)
        neg_co_tensor = torch.tensor([co for _, co in neg_edges_list], dtype=torch.long)
        
        return torch.stack([neg_dc_tensor, neg_co_tensor])
    
    train_neg = sample_negatives(train_edges, train_county_idx, neg_sampling_ratio, all_edges_set)
    val_neg = sample_negatives(val_edges, val_county_idx, neg_sampling_ratio, all_edges_set)
    test_neg = sample_negatives(test_edges, test_county_idx, neg_sampling_ratio, all_edges_set)
    
    # Validate that negative samples don't overlap with positive edges
    def validate_negatives(neg_edges, pos_edges, split_name):
        if neg_edges.shape[1] == 0:
            return
        neg_set = set()
        for i in range(neg_edges.shape[1]):
            neg_set.add((neg_edges[0, i].item(), neg_edges[1, i].item()))
        
        pos_set = set()
        for i in range(pos_edges.shape[1]):
            pos_set.add((pos_edges[0, i].item(), pos_edges[1, i].item()))
        
        overlap = neg_set & pos_set
        if overlap:
            raise ValueError(f"Negative samples in {split_name} overlap with positive edges: {len(overlap)} edges")
        # Also check against all edges
        overlap_all = neg_set & all_edges_set
        if overlap_all:
            raise ValueError(f"Negative samples in {split_name} overlap with existing edges: {len(overlap_all)} edges")
    
    validate_negatives(train_neg, train_edges, "train")
    validate_negatives(val_neg, val_edges, "val")
    validate_negatives(test_neg, test_edges, "test")
    
    print(f"Negative samples validated: train={train_neg.shape[1]}, val={val_neg.shape[1]}, test={test_neg.shape[1]}")
    
    # Build split data objects
    def create_split_data(msg_edges, pos_sup_edges, neg_sup_edges):
        # Clone the full graph - this preserves ALL nodes and ALL other edge types unchanged:
        #   - powerplant--located_in-->county: FULLY INTACT (all edges preserved)
        #   - county--borders-->county: FULLY INTACT (all edges preserved)
        #   - All node features: preserved
        # These other relations can safely connect to test counties - they're just context
        # for the RGCN encoder, similar to how test nodes remain in the graph for transductive
        # node classification.
        split_data = data.clone()
        
        # Message passing edges: Only modify the target relation
        # For datacenter--located_in-->county, only train edges are included in message passing
        # Val/test edges are excluded to prevent leakage during evaluation
        split_data[edge_type].edge_index = msg_edges
        
        # Add reverse edges if reverse edge type exists (e.g., from ToUndirected transform)
        if rev_edge_type in data.edge_types:
            split_data[rev_edge_type].edge_index = msg_edges.flip(0)
        
        # Supervision edges: These are the edges we predict (positives + negatives)
        # Note: For val/test splits, these edges are NOT in the message passing graph above
        edge_label_index = torch.cat([pos_sup_edges, neg_sup_edges], dim=1)
        edge_label = torch.cat([
            torch.ones(pos_sup_edges.shape[1]),
            torch.zeros(neg_sup_edges.shape[1])
        ])
        
        split_data[edge_type].edge_label_index = edge_label_index
        split_data[edge_type].edge_label = edge_label
        
        return split_data
    
    # Create split data objects for link prediction:
    # - Train: message pass on train edges, supervise on train edges
    # - Val: message pass on train edges, supervise on val edges (unseen counties)
    # - Test: message pass on train edges, supervise on test edges (unseen counties)
    print(f"\nCreating split data objects for link prediction...")
    train_data = create_split_data(train_edges, train_edges, train_neg)
    val_data = create_split_data(train_edges, val_edges, val_neg)
    test_data = create_split_data(train_edges, test_edges, test_neg)
    
    # Verify that other relations are preserved in message passing graph
    print(f"\nMessage passing graph structure:")
    print(f"  Target relation {edge_type}: {train_data[edge_type].edge_index.shape[1]} edges (train only)")
    for other_edge_type in data.edge_types:
        if other_edge_type != edge_type and other_edge_type != rev_edge_type:
            original_count = data[other_edge_type].edge_index.shape[1]
            split_count = train_data[other_edge_type].edge_index.shape[1]
            status = "✓" if original_count == split_count else "✗"
            print(f"  {other_edge_type}: {split_count} edges {status} (preserved from original {original_count})")
    
    print(f"\nSupervision edges per split:")
    print(f"  Train: {train_data[edge_type].edge_label_index.shape[1]} supervision edges "
          f"({train_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~train_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    print(f"  Val: {val_data[edge_type].edge_label_index.shape[1]} supervision edges "
          f"({val_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~val_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    print(f"  Test: {test_data[edge_type].edge_label_index.shape[1]} supervision edges "
          f"({test_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~test_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    
    return train_data, val_data, test_data


def split_edges_transductive(
    data: HeteroData,
    edge_type: tuple = ('datacenter', 'located_in', 'county'),
    rev_edge_type: tuple = ('county', 'rev_located_in', 'datacenter'),
    neg_sampling_ratio: float = 1.0,
    train_ratio: float = 0.7,
    val_ratio: float = 0.1,
    test_ratio: float = 0.2,
    seed: int = 42,
):
    """
    Split edges randomly for transductive link prediction.
    
    This function randomly splits the target relation edges into train/val/test
    while keeping ALL nodes visible in all splits. This is the correct approach
    for transductive link prediction where we want to predict missing edges
    between nodes that are already in the graph.
    
    Message Passing Graph (for RGCN encoder):
        - Includes ALL nodes: counties, datacenters, powerplants
        - Includes ALL relations EXCEPT the target relation:
            * powerplant--located_in-->county: FULLY INTACT (all edges preserved)
            * county--borders-->county: FULLY INTACT (all edges preserved)
        - For target relation (datacenter--located_in-->county):
            * ONLY train edges are included in edge_index for message passing
            * Val and test edges are EXCLUDED from message passing to prevent leakage
    
    Supervision Edges:
        - train_data: supervise on train edges (positives + negatives)
        - val_data: supervise on val edges (positives + negatives) - these edges are NOT
          in the message passing graph
        - test_data: supervise on test edges (positives + negatives) - these edges are NOT
          in the message passing graph
    
    Negative Sampling:
        - For each positive edge, sample `neg_ratio` negative edges where:
          - The datacenter is the same as the positive edge
          - The county is randomly sampled from ALL counties (not split-specific)
          - The (dc, county) pair doesn't exist in the original graph
    
    Args:
        data: HeteroData object with the graph
        edge_type: Edge type to split for link prediction. Default is ('datacenter', 'located_in', 'county')
        rev_edge_type: Reverse edge type (if exists in data after ToUndirected transform)
        neg_sampling_ratio: Number of negative samples per positive edge
        train_ratio: Proportion of edges for training (default: 0.7)
        val_ratio: Proportion of edges for validation (default: 0.1)
        test_ratio: Proportion of edges for testing (default: 0.2)
        seed: Random seed for reproducibility (default: 42)
    
    Returns:
        train_data, val_data, test_data: Three HeteroData objects where:
            - train_data: message pass on train edges, supervise on train edges
            - val_data: message pass on train edges, supervise on val edges
            - test_data: message pass on train edges, supervise on test edges
            
        Each split data has:
            - edge_index: message passing edges (train edges only for val/test)
            - edge_label_index: supervision edges (positives + negatives)
            - edge_label: labels (1 for positive, 0 for negative)
            - All other edge types preserved unchanged from original data
    """
    # Validate ratios sum to 1.0
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")
    
    # Validate edge types exist in data
    if edge_type not in data.edge_types:
        raise ValueError(f"Edge type {edge_type} not found in data. Available types: {data.edge_types}")
    
    print(f"Link prediction target: {edge_type}")
    print(f"  Total edges: {data[edge_type].edge_index.shape[1]}")
    
    # Get DC -> county edges
    edge_index = data[edge_type].edge_index
    num_edges = edge_index.shape[1]
    
    # Set random seed for reproducibility
    torch.manual_seed(seed)
    np.random.seed(seed)
    
    # Randomly shuffle edge indices
    perm = torch.randperm(num_edges)
    shuffled_edges = edge_index[:, perm]
    
    # Split edges into train/val/test
    num_train = int(num_edges * train_ratio)
    num_val = int(num_edges * val_ratio)
    num_test = num_edges - num_train - num_val  # Remaining edges go to test
    
    train_edges = shuffled_edges[:, :num_train]
    val_edges = shuffled_edges[:, num_train:num_train + num_val]
    test_edges = shuffled_edges[:, num_train + num_val:]
    
    print(f"Edge splits: train={num_train}, val={num_val}, test={num_test}")
    print(f"  (Edges are randomly split for transductive link prediction)")
    
    # Build a set of all existing (dc, county) pairs to avoid sampling them as negatives
    all_edges_set = set()
    for i in range(edge_index.shape[1]):
        dc_idx = edge_index[0, i].item()
        co_idx = edge_index[1, i].item()
        all_edges_set.add((dc_idx, co_idx))
    
    # Get all county indices in the graph (for negative sampling from ALL counties)
    all_county_indices = set(range(data['county'].x.shape[0]))
    num_counties = len(all_county_indices)
    
    # Negative sampling function
    def sample_negatives(pos_edges, ratio, existing_edges_set, all_county_set):
        num_pos = pos_edges.shape[1]
        if num_pos == 0:
            return torch.empty((2, 0), dtype=torch.long)
        
        num_neg = int(num_pos * ratio)
        if num_neg == 0:
            return torch.empty((2, 0), dtype=torch.long)
        
        # Reuse datacenter indices from positive edges
        neg_dc = pos_edges[0].repeat((int(ratio) + 1))[:num_neg]
        
        neg_edges_list = []
        skipped_count = 0
        for dc_idx in neg_dc:
            dc_idx_val = dc_idx.item()
            # Get counties this datacenter is already connected to
            dc_connected_counties = {co for (dc, co) in existing_edges_set if dc == dc_idx_val}
            
            # Get valid counties for negative sampling (all counties not already connected)
            candidate_counties = [co for co in all_county_set if co not in dc_connected_counties]
            
            if len(candidate_counties) == 0:
                # This datacenter is connected to ALL counties - skip it
                skipped_count += 1
                continue
            
            # Sample a random county from candidates
            sampled_county = candidate_counties[torch.randint(len(candidate_counties), (1,)).item()]
            neg_edges_list.append((dc_idx_val, sampled_county))
        
        if skipped_count > 0:
            print(f"  Warning: Skipped {skipped_count} negative samples (datacenters connected to all counties)")
        
        # Convert to tensor
        if len(neg_edges_list) == 0:
            return torch.empty((2, 0), dtype=torch.long)
        
        neg_dc_tensor = torch.tensor([dc for dc, _ in neg_edges_list], dtype=torch.long)
        neg_co_tensor = torch.tensor([co for _, co in neg_edges_list], dtype=torch.long)
        
        return torch.stack([neg_dc_tensor, neg_co_tensor])
    
    train_neg = sample_negatives(train_edges, neg_sampling_ratio, all_edges_set, all_county_indices)
    val_neg = sample_negatives(val_edges, neg_sampling_ratio, all_edges_set, all_county_indices)
    test_neg = sample_negatives(test_edges, neg_sampling_ratio, all_edges_set, all_county_indices)
    
    # Validate that negative samples don't overlap with positive edges
    def validate_negatives(neg_edges, pos_edges, split_name):
        if neg_edges.shape[1] == 0:
            return
        neg_set = set()
        for i in range(neg_edges.shape[1]):
            neg_set.add((neg_edges[0, i].item(), neg_edges[1, i].item()))
        
        pos_set = set()
        for i in range(pos_edges.shape[1]):
            pos_set.add((pos_edges[0, i].item(), pos_edges[1, i].item()))
        
        overlap = neg_set & pos_set
        if overlap:
            raise ValueError(f"Negative samples in {split_name} overlap with positive edges: {len(overlap)} edges")
        # Also check against all edges
        overlap_all = neg_set & all_edges_set
        if overlap_all:
            raise ValueError(f"Negative samples in {split_name} overlap with existing edges: {len(overlap_all)} edges")
    
    validate_negatives(train_neg, train_edges, "train")
    validate_negatives(val_neg, val_edges, "val")
    validate_negatives(test_neg, test_edges, "test")
    
    print(f"Negative samples validated: train={train_neg.shape[1]}, val={val_neg.shape[1]}, test={test_neg.shape[1]}")
    
    # Build split data objects
    def create_split_data(msg_edges, pos_sup_edges, neg_sup_edges):
        # Clone the full graph - this preserves ALL nodes and ALL other edge types unchanged:
        #   - powerplant--located_in-->county: FULLY INTACT (all edges preserved)
        #   - county--borders-->county: FULLY INTACT (all edges preserved)
        #   - All node features: preserved
        split_data = data.clone()
        
        # Message passing edges: Only modify the target relation
        # For datacenter--located_in-->county, only train edges are included in message passing
        # Val/test edges are excluded to prevent leakage during evaluation
        split_data[edge_type].edge_index = msg_edges
        
        # Add reverse edges if reverse edge type exists (e.g., from ToUndirected transform)
        if rev_edge_type in data.edge_types:
            split_data[rev_edge_type].edge_index = msg_edges.flip(0)
        
        # Supervision edges: These are the edges we predict (positives + negatives)
        # Note: For val/test splits, these edges are NOT in the message passing graph above
        edge_label_index = torch.cat([pos_sup_edges, neg_sup_edges], dim=1)
        edge_label = torch.cat([
            torch.ones(pos_sup_edges.shape[1]),
            torch.zeros(neg_sup_edges.shape[1])
        ])
        
        split_data[edge_type].edge_label_index = edge_label_index
        split_data[edge_type].edge_label = edge_label
        
        return split_data
    
    # Create split data objects for link prediction:
    # - Train: message pass on train edges, supervise on train edges
    # - Val: message pass on train edges, supervise on val edges
    # - Test: message pass on train edges, supervise on test edges
    print(f"\nCreating split data objects for link prediction...")
    train_data = create_split_data(train_edges, train_edges, train_neg)
    val_data = create_split_data(train_edges, val_edges, val_neg)
    test_data = create_split_data(train_edges, test_edges, test_neg)
    
    # Verify that other relations are preserved in message passing graph
    print(f"\nMessage passing graph structure:")
    print(f"  Target relation {edge_type}: {train_data[edge_type].edge_index.shape[1]} edges (train only)")
    for other_edge_type in data.edge_types:
        if other_edge_type != edge_type and other_edge_type != rev_edge_type:
            original_count = data[other_edge_type].edge_index.shape[1]
            split_count = train_data[other_edge_type].edge_index.shape[1]
            status = "✓" if original_count == split_count else "✗"
            print(f"  {other_edge_type}: {split_count} edges {status} (preserved from original {original_count})")
    
    print(f"\nSupervision edges per split:")
    print(f"  Train: {train_data[edge_type].edge_label_index.shape[1]} supervision edges "
          f"({train_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~train_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    print(f"  Val: {val_data[edge_type].edge_label_index.shape[1]} supervision edges "
          f"({val_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~val_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    print(f"  Test: {test_data[edge_type].edge_label_index.shape[1]} supervision edges "
          f"({test_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~test_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    
    return train_data, val_data, test_data


# ---------------------------------------------------------------------
# Save and load splits
# ---------------------------------------------------------------------
def save_splits(
    train_data: HeteroData,
    val_data: HeteroData,
    test_data: HeteroData,
    save_path: Path = HETERO_SPLITS_PT,
    neg_sampling_ratio: float = 1.0,
):
    """Save train/val/test splits to a single .pt file."""
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save({
        'train': train_data,
        'val': val_data,
        'test': test_data,
        'metadata': {
            'neg_sampling_ratio': neg_sampling_ratio,
            'split_source': str(SPLIT_INDICES_PT),
            'num_train_edges': train_data['datacenter', 'located_in', 'county'].edge_label.shape[0],
            'num_val_edges': val_data['datacenter', 'located_in', 'county'].edge_label.shape[0],
            'num_test_edges': test_data['datacenter', 'located_in', 'county'].edge_label.shape[0],
        }
    }, save_path)
    
    print(f"Saved splits to: {save_path}")


def load_splits(
    load_path: Path = HETERO_SPLITS_PT,
) -> tuple[HeteroData, HeteroData, HeteroData]:
    """Load train/val/test splits from .pt file."""
    if not load_path.exists():
        raise FileNotFoundError(f"Splits file not found: {load_path}")
    
    splits = torch.load(load_path, map_location="cpu")
    print(f"Loaded splits from: {load_path}")
    print(f"  Metadata: {splits['metadata']}")
    
    return splits['train'], splits['val'], splits['test']


# ---------------------------------------------------------------------
# Visualization function
# ---------------------------------------------------------------------
def visualize_subgraph(
    data: HeteroData,
    seed_county_idx: int = None,
    max_counties: int = 10,
    max_depth: int = 1,
    figsize: tuple = (12, 8),
    save_path: Path = None,
) -> None:
    """
    Visualize a subsection of the heterogeneous graph.
    
    Args:
        data: HeteroData object
        seed_county_idx: Starting county index. If None, picks a random county with datacenters/powerplants
        max_counties: Maximum number of counties to include
        max_depth: Maximum depth of neighbors to include (1 = direct neighbors only)
        figsize: Figure size for matplotlib
        save_path: Path to save the figure. If None, displays interactively.
    """
    num_counties = data["county"].x.shape[0]
    num_datacenters = data["datacenter"].x.shape[0]
    num_powerplants = data["powerplant"].x.shape[0]
    
    # Get edge indices
    dc_to_co = data["datacenter", "located_in", "county"].edge_index
    pp_to_co = data["powerplant", "located_in", "county"].edge_index
    
    # Find seed counties to ensure all node types are included
    counties_with_datacenters = set()
    counties_with_powerplants = set()
    
    if dc_to_co.shape[1] > 0:
        counties_with_datacenters.update(dc_to_co[1].tolist())
    if pp_to_co.shape[1] > 0:
        counties_with_powerplants.update(pp_to_co[1].tolist())
    
    # Ensure we include at least one county with each type
    if seed_county_idx is None:
        # Prefer a county that has both, otherwise pick one with datacenters
        counties_with_both = counties_with_datacenters & counties_with_powerplants
        if counties_with_both:
            seed_county_idx = list(counties_with_both)[0]
        elif counties_with_datacenters:
            seed_county_idx = list(counties_with_datacenters)[0]
        elif counties_with_powerplants:
            seed_county_idx = list(counties_with_powerplants)[0]
        else:
            seed_county_idx = 0
    
    # Ensure we explicitly include counties with datacenters and powerplants
    counties_to_include = set([seed_county_idx])
    
    # Add at least one county with a datacenter if we don't have one
    if not (counties_to_include & counties_with_datacenters) and counties_with_datacenters:
        counties_to_include.add(list(counties_with_datacenters)[0])
    
    # Add at least one county with a powerplant if we don't have one
    if not (counties_to_include & counties_with_powerplants) and counties_with_powerplants:
        counties_to_include.add(list(counties_with_powerplants)[0])
    
    print(f"Visualizing subgraph starting from county {seed_county_idx}")
    if len(counties_to_include) > 1:
        print(f"  Added counties to ensure all node types: {counties_to_include}")
    
    # Build subgraph using BFS starting from initial counties
    queue = [(co_idx, 0) for co_idx in counties_to_include]  # (county_idx, depth)
    
    # Get county borders
    co_to_co = data["county", "borders", "county"].edge_index
    co_to_co_dict = defaultdict(set)
    for i in range(co_to_co.shape[1]):
        src, dst = co_to_co[0, i].item(), co_to_co[1, i].item()
        co_to_co_dict[src].add(dst)
        co_to_co_dict[dst].add(src)
    
    # BFS to find neighboring counties
    while queue and len(counties_to_include) < max_counties:
        current, depth = queue.pop(0)
        if depth >= max_depth:
            continue
        
        for neighbor in co_to_co_dict.get(current, []):
            if neighbor not in counties_to_include and len(counties_to_include) < max_counties:
                counties_to_include.add(neighbor)
                queue.append((neighbor, depth + 1))
    
    counties_to_include = sorted(list(counties_to_include))
    print(f"  Including {len(counties_to_include)} counties")
    
    # Find datacenters and powerplants in these counties (already have dc_to_co and pp_to_co)
    
    datacenters_to_include = set()
    for i in range(dc_to_co.shape[1]):
        dc_idx, co_idx = dc_to_co[0, i].item(), dc_to_co[1, i].item()
        if co_idx in counties_to_include:
            datacenters_to_include.add(dc_idx)
    
    powerplants_to_include = set()
    for i in range(pp_to_co.shape[1]):
        pp_idx, co_idx = pp_to_co[0, i].item(), pp_to_co[1, i].item()
        if co_idx in counties_to_include:
            powerplants_to_include.add(pp_idx)
    
    datacenters_to_include = sorted(list(datacenters_to_include))
    powerplants_to_include = sorted(list(powerplants_to_include))
    
    # Ensure we have at least one of each node type
    if len(datacenters_to_include) == 0 and dc_to_co.shape[1] > 0:
        print("  Warning: No datacenters found in selected counties. Adding one...")
        # Add the first datacenter's county
        first_dc_county = dc_to_co[1, 0].item()
        counties_to_include.add(first_dc_county)
        datacenters_to_include = [dc_to_co[0, 0].item()]
    
    if len(powerplants_to_include) == 0 and pp_to_co.shape[1] > 0:
        print("  Warning: No powerplants found in selected counties. Adding one...")
        # Add the first powerplant's county
        first_pp_county = pp_to_co[1, 0].item()
        counties_to_include.add(first_pp_county)
        powerplants_to_include = [pp_to_co[0, 0].item()]
    
    counties_to_include = sorted(list(counties_to_include))
    datacenters_to_include = sorted(list(set(datacenters_to_include)))
    powerplants_to_include = sorted(list(set(powerplants_to_include)))
    
    print(f"  Final subgraph: {len(counties_to_include)} counties, {len(datacenters_to_include)} datacenters, {len(powerplants_to_include)} powerplants")
    
    # Create NetworkX graph for visualization
    G = nx.Graph()
    
    # Add nodes with attributes
    for co_idx in counties_to_include:
        G.add_node(f"county_{co_idx}", node_type="county", idx=co_idx)
    
    for dc_idx in datacenters_to_include:
        G.add_node(f"datacenter_{dc_idx}", node_type="datacenter", idx=dc_idx)
    
    for pp_idx in powerplants_to_include:
        G.add_node(f"powerplant_{pp_idx}", node_type="powerplant", idx=pp_idx)
    
    # Add edges
    # County borders
    for co_idx in counties_to_include:
        for neighbor in co_to_co_dict.get(co_idx, []):
            if neighbor in counties_to_include:
                G.add_edge(f"county_{co_idx}", f"county_{neighbor}", edge_type="borders")
    
    # Datacenter -> County
    for i in range(dc_to_co.shape[1]):
        dc_idx, co_idx = dc_to_co[0, i].item(), dc_to_co[1, i].item()
        if co_idx in counties_to_include and dc_idx in datacenters_to_include:
            G.add_edge(f"datacenter_{dc_idx}", f"county_{co_idx}", edge_type="located_in")
    
    # Powerplant -> County
    for i in range(pp_to_co.shape[1]):
        pp_idx, co_idx = pp_to_co[0, i].item(), pp_to_co[1, i].item()
        if co_idx in counties_to_include and pp_idx in powerplants_to_include:
            G.add_edge(f"powerplant_{pp_idx}", f"county_{co_idx}", edge_type="located_in")
    
    # Layout
    pos = nx.spring_layout(G, k=1.5, iterations=50, seed=42)
    
    # Plot
    fig, ax = plt.subplots(figsize=figsize)
    
    # Separate nodes by type
    county_nodes = [n for n in G.nodes() if G.nodes[n]["node_type"] == "county"]
    datacenter_nodes = [n for n in G.nodes() if G.nodes[n]["node_type"] == "datacenter"]
    powerplant_nodes = [n for n in G.nodes() if G.nodes[n]["node_type"] == "powerplant"]
    
    # Separate edges by type
    border_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_type") == "borders"]
    located_edges = [(u, v) for u, v, d in G.edges(data=True) if d.get("edge_type") == "located_in"]
    
    # Draw edges
    nx.draw_networkx_edges(G, pos, edgelist=border_edges, alpha=0.3, edge_color="gray", width=1.5, ax=ax)
    nx.draw_networkx_edges(G, pos, edgelist=located_edges, alpha=0.5, edge_color="orange", width=2, style="dashed", ax=ax)
    
    # Draw nodes
    nx.draw_networkx_nodes(G, pos, nodelist=county_nodes, node_color="lightblue", node_size=500, alpha=0.8, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=datacenter_nodes, node_color="green", node_size=400, alpha=0.8, ax=ax)
    nx.draw_networkx_nodes(G, pos, nodelist=powerplant_nodes, node_color="red", node_size=400, alpha=0.8, ax=ax)
    
    # Draw labels (simplified - only show indices)
    labels = {n: str(G.nodes[n]["idx"]) for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, font_size=8, ax=ax)
    
    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="lightblue", label="County"),
        Patch(facecolor="green", label="Datacenter"),
        Patch(facecolor="red", label="Powerplant"),
        Patch(facecolor="gray", label="Borders"),
        Patch(facecolor="orange", label="Located In"),
    ]
    ax.legend(handles=legend_elements, loc="upper right")
    
    ax.set_title(f"Heterogeneous Graph Subgraph\n{len(counties_to_include)} counties, {len(datacenters_to_include)} datacenters, {len(powerplants_to_include)} powerplants")
    ax.axis("off")
    
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Saved visualization to: {save_path}")
    else:
        plt.show()


# ---------------------------------------------------------------------
# Main execution (when run as script)
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 80)
    print("Loading Heterogeneous Graph")
    print("=" * 80)
    
    print(f"\nLoading edge indices from: {EDGES_NPZ}")
    edges_data = np.load(EDGES_NPZ)
    print(f"  Datacenter -> County: {edges_data['datacenter_to_county'].shape}")
    print(f"  Powerplant -> County: {edges_data['powerplant_to_county'].shape}")
    print(f"  County -> County: {edges_data['county_to_county'].shape}")
    
    print(f"\nLoading feature matrices...")
    county_features = np.load(COUNTY_FEATURES_NPY)
    datacenter_features = np.load(DATACENTER_FEATURES_NPY)
    powerplant_features = np.load(POWERPLANT_FEATURES_NPY)
    print(f"  County features: {county_features.shape}")
    print(f"  Datacenter features: {datacenter_features.shape}")
    print(f"  Powerplant features: {powerplant_features.shape}")
    
    # Load graph
    data = load_hetero_graph()
    
    # Validation and summary
    print("\n" + "=" * 80)
    print("Graph Validation & Summary")
    print("=" * 80)
    
    # Check node counts
    num_counties = data["county"].x.shape[0]
    num_datacenters = data["datacenter"].x.shape[0]
    num_powerplants = data["powerplant"].x.shape[0]
    
    print(f"\nNode counts:")
    print(f"  Counties: {num_counties}")
    print(f"  Datacenters: {num_datacenters}")
    print(f"  Powerplants: {num_powerplants}")
    print(f"  Total: {num_counties + num_datacenters + num_powerplants}")
    
    # Check edge counts
    print(f"\nEdge counts:")
    for edge_type in data.edge_types:
        num_edges = data[edge_type].edge_index.shape[1]
        print(f"  {edge_type}: {num_edges}")
    
    # Validate edge indices are within valid ranges
    print(f"\nValidating edge indices...")
    
    # Check datacenter -> county edges
    max_dc_idx = data["datacenter", "located_in", "county"].edge_index[0].max().item()
    max_co_idx_from_dc = data["datacenter", "located_in", "county"].edge_index[1].max().item()
    assert max_dc_idx < num_datacenters, f"Invalid datacenter index: {max_dc_idx} >= {num_datacenters}"
    assert max_co_idx_from_dc < num_counties, f"Invalid county index: {max_co_idx_from_dc} >= {num_counties}"
    print(f"  ✓ Datacenter -> County edges: valid")
    
    # Check powerplant -> county edges
    max_pp_idx = data["powerplant", "located_in", "county"].edge_index[0].max().item()
    max_co_idx_from_pp = data["powerplant", "located_in", "county"].edge_index[1].max().item()
    assert max_pp_idx < num_powerplants, f"Invalid powerplant index: {max_pp_idx} >= {num_powerplants}"
    assert max_co_idx_from_pp < num_counties, f"Invalid county index: {max_co_idx_from_pp} >= {num_counties}"
    print(f"  ✓ Powerplant -> County edges: valid")
    
    # Check county -> county edges
    max_co_idx_1 = data["county", "borders", "county"].edge_index[0].max().item()
    max_co_idx_2 = data["county", "borders", "county"].edge_index[1].max().item()
    assert max_co_idx_1 < num_counties, f"Invalid county index: {max_co_idx_1} >= {num_counties}"
    assert max_co_idx_2 < num_counties, f"Invalid county index: {max_co_idx_2} >= {num_counties}"
    print(f"  ✓ County -> County edges: valid")
    
    print("\n" + "=" * 80)
    print(f"\n{data}")
    print(f"\n✅ Heterogeneous graph loaded and validated successfully!")
    print("=" * 80)
    
    # Split the graph for link prediction on Datacenter--locatedin->county edges
    print("\n" + "=" * 80)
    print("Splitting Graph for Link Prediction: Datacenter--locatedin->county")
    print("=" * 80)
    print("Edge type: ('datacenter', 'located_in', 'county')")
    train_data, val_data, test_data = split_edges_by_county_idx(
        data,
        edge_type=('datacenter', 'located_in', 'county'),  # Explicitly specify for link prediction
        neg_sampling_ratio=1.0
    )
    
    # Save the splits
    print("\n" + "=" * 80)
    print("Saving Splits")
    print("=" * 80)
    save_splits(train_data, val_data, test_data, neg_sampling_ratio=1.0)
    
    # Optionally load the splits back to verify
    print("\n" + "=" * 80)
    print("Loading Splits (verification)")
    print("=" * 80)
    train_data_loaded, val_data_loaded, test_data_loaded = load_splits()
    print("✅ Splits loaded successfully!")
    
    # Optional: Visualize a subgraph
    try:
        print("\n" + "=" * 80)
        print("Generating subgraph visualization...")
        print("=" * 80)
        visualize_subgraph(
            data,
            seed_county_idx=None,  # Will auto-select a county with datacenters/powerplants
            max_counties=15,
            max_depth=1,  # Include direct neighbors only
            save_path=None,  # Set to a Path to save instead of displaying
        )
    except Exception as e:
        print(f"  Could not generate visualization: {e}")
        print("  (This is optional and doesn't affect graph loading)")
