"""
build_graph.py

Build heterogeneous graph PyTorch Geometric object and train/val/test splits.

Loads edges and features created by build_edges.py and build_features.py,
constructs a HeteroData object, applies ToUndirected transform, creates
splits for link prediction, and saves everything.
"""

import json
import numpy as np
import torch
from pathlib import Path
from torch_geometric.data import HeteroData
from torch_geometric.transforms import ToUndirected

# ---------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------
BASE_DIR = Path(__file__).parent
EXPERIMENTS_DIR = BASE_DIR.parent.parent.parent / "experiments" / "Heterogeneous_RGCN_Training"
MODELS_DIR = EXPERIMENTS_DIR / "processed_data" / "Models"
FEATURES_DIR = MODELS_DIR / "features"

# Input files (created by build_edges.py and build_features.py)
EDGES_NPZ = MODELS_DIR / "graph_edges.npz"
MAPPINGS_JSON = MODELS_DIR / "node_mappings.json"
COUNTY_FEATURES_NPY = FEATURES_DIR / "county_features.npy"
DATACENTER_FEATURES_NPY = FEATURES_DIR / "datacenter_features.npy"
POWERPLANT_FEATURES_NPY = FEATURES_DIR / "powerplant_features.npy"

# Output files
HETERO_GRAPH_PT = MODELS_DIR / "hetero_graph.pt"
HETERO_SPLITS_PT = MODELS_DIR / "hetero_splits.pt"

# ---------------------------------------------------------------------
# Helper functions
# ---------------------------------------------------------------------
def create_hetero_graph(
    edges_npz: Path,
    county_features_npy: Path,
    datacenter_features_npy: Path,
    powerplant_features_npy: Path,
    apply_undirected: bool = True,
) -> HeteroData:
    """
    Create HeteroData object from edges and features.
    
    Args:
        edges_npz: Path to graph_edges.npz file
        county_features_npy: Path to county features .npy file
        datacenter_features_npy: Path to datacenter features .npy file
        powerplant_features_npy: Path to powerplant features .npy file
        apply_undirected: Whether to apply ToUndirected transform
    
    Returns:
        HeteroData object with nodes and edges
    """
    print("Loading edges and features...")
    
    # Load edges
    edges_data = np.load(edges_npz)
    datacenter_to_county = edges_data["datacenter_to_county"]
    powerplant_to_county = edges_data["powerplant_to_county"]
    county_to_county = edges_data["county_to_county"]
    
    print(f"  Datacenter -> County: {datacenter_to_county.shape}")
    print(f"  Powerplant -> County: {powerplant_to_county.shape}")
    print(f"  County -> County: {county_to_county.shape}")
    
    # Load features
    county_features = np.load(county_features_npy)
    datacenter_features = np.load(datacenter_features_npy)
    powerplant_features = np.load(powerplant_features_npy)
    
    print(f"  County features: {county_features.shape}")
    print(f"  Datacenter features: {datacenter_features.shape}")
    print(f"  Powerplant features: {powerplant_features.shape}")
    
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
        print("\nApplying ToUndirected transform...")
        transform = ToUndirected()
        data = transform(data)
        print("  ✓ Graph is now undirected")
    
    return data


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
    
    Args:
        data: HeteroData object with the graph
        edge_type: Edge type to split for link prediction
        rev_edge_type: Reverse edge type (if exists in data after ToUndirected transform)
        neg_sampling_ratio: Number of negative samples per positive edge
        train_ratio: Proportion of edges for training (default: 0.7)
        val_ratio: Proportion of edges for validation (default: 0.1)
        test_ratio: Proportion of edges for testing (default: 0.2)
        seed: Random seed for reproducibility (default: 42)
    
    Returns:
        train_data, val_data, test_data: Three HeteroData objects with splits
    """
    # Validate ratios sum to 1.0
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError(f"Ratios must sum to 1.0, got {train_ratio + val_ratio + test_ratio}")
    
    # Validate edge types exist in data
    if edge_type not in data.edge_types:
        raise ValueError(f"Edge type {edge_type} not found in data. Available types: {data.edge_types}")
    
    print(f"\nSplitting edges for link prediction: {edge_type}")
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
    
    print(f"  Edge splits: train={num_train}, val={num_val}, test={num_test}")
    
    # Build a set of all existing (dc, county) pairs to avoid sampling them as negatives
    all_edges_set = set()
    for i in range(edge_index.shape[1]):
        dc_idx = edge_index[0, i].item()
        co_idx = edge_index[1, i].item()
        all_edges_set.add((dc_idx, co_idx))
    
    # Get all county indices in the graph (for negative sampling from ALL counties)
    all_county_indices = set(range(data['county'].x.shape[0]))
    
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
    
    print(f"  Negative samples: train={train_neg.shape[1]}, val={val_neg.shape[1]}, test={test_neg.shape[1]}")
    
    # Build split data objects
    def create_split_data(msg_edges, pos_sup_edges, neg_sup_edges):
        # Clone the full graph - preserves ALL nodes and ALL other edge types unchanged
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
    print(f"\nCreating split data objects...")
    train_data = create_split_data(train_edges, train_edges, train_neg)
    val_data = create_split_data(train_edges, val_edges, val_neg)
    test_data = create_split_data(train_edges, test_edges, test_neg)
    
    print(f"\nSupervision edges per split:")
    print(f"  Train: {train_data[edge_type].edge_label_index.shape[1]} edges "
          f"({train_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~train_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    print(f"  Val: {val_data[edge_type].edge_label_index.shape[1]} edges "
          f"({val_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~val_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    print(f"  Test: {test_data[edge_type].edge_label_index.shape[1]} edges "
          f"({test_data[edge_type].edge_label.sum().int().item()} pos, "
          f"{(~test_data[edge_type].edge_label.bool()).sum().int().item()} neg)")
    
    return train_data, val_data, test_data


# ---------------------------------------------------------------------
# Main execution
# ---------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 80)
    print("Building Heterogeneous Graph and Splits")
    print("=" * 80)
    
    # Validate input files exist
    print("\nValidating input files...")
    required_files = [
        EDGES_NPZ,
        MAPPINGS_JSON,
        COUNTY_FEATURES_NPY,
        DATACENTER_FEATURES_NPY,
        POWERPLANT_FEATURES_NPY,
    ]
    
    for file_path in required_files:
        if not file_path.exists():
            raise FileNotFoundError(f"Required file not found: {file_path}")
        print(f"  ✓ {file_path.name}")
    
    # Create output directory
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    
    # ---------------------------------------------------------------------
    # Build graph
    # ---------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Building Heterogeneous Graph")
    print("=" * 80)
    
    data = create_hetero_graph(
        edges_npz=EDGES_NPZ,
        county_features_npy=COUNTY_FEATURES_NPY,
        datacenter_features_npy=DATACENTER_FEATURES_NPY,
        powerplant_features_npy=POWERPLANT_FEATURES_NPY,
        apply_undirected=True,
    )
    
    # Validation and summary
    print("\n" + "=" * 80)
    print("Graph Summary")
    print("=" * 80)
    
    num_counties = data["county"].x.shape[0]
    num_datacenters = data["datacenter"].x.shape[0]
    num_powerplants = data["powerplant"].x.shape[0]
    
    print(f"\nNode counts:")
    print(f"  Counties: {num_counties:,}")
    print(f"  Datacenters: {num_datacenters:,}")
    print(f"  Powerplants: {num_powerplants:,}")
    print(f"  Total: {num_counties + num_datacenters + num_powerplants:,}")
    
    print(f"\nEdge counts:")
    for edge_type in data.edge_types:
        num_edges = data[edge_type].edge_index.shape[1]
        print(f"  {edge_type}: {num_edges:,}")
    
    # Validate edge indices are within valid ranges
    print(f"\nValidating edge indices...")
    
    # Check datacenter -> county edges
    if data["datacenter", "located_in", "county"].edge_index.shape[1] > 0:
        max_dc_idx = data["datacenter", "located_in", "county"].edge_index[0].max().item()
        max_co_idx_from_dc = data["datacenter", "located_in", "county"].edge_index[1].max().item()
        assert max_dc_idx < num_datacenters, f"Invalid datacenter index: {max_dc_idx} >= {num_datacenters}"
        assert max_co_idx_from_dc < num_counties, f"Invalid county index: {max_co_idx_from_dc} >= {num_counties}"
        print(f"  ✓ Datacenter -> County edges: valid")
    
    # Check powerplant -> county edges
    if data["powerplant", "located_in", "county"].edge_index.shape[1] > 0:
        max_pp_idx = data["powerplant", "located_in", "county"].edge_index[0].max().item()
        max_co_idx_from_pp = data["powerplant", "located_in", "county"].edge_index[1].max().item()
        assert max_pp_idx < num_powerplants, f"Invalid powerplant index: {max_pp_idx} >= {num_powerplants}"
        assert max_co_idx_from_pp < num_counties, f"Invalid county index: {max_co_idx_from_pp} >= {num_counties}"
        print(f"  ✓ Powerplant -> County edges: valid")
    
    # Check county -> county edges
    if data["county", "borders", "county"].edge_index.shape[1] > 0:
        max_co_idx_1 = data["county", "borders", "county"].edge_index[0].max().item()
        max_co_idx_2 = data["county", "borders", "county"].edge_index[1].max().item()
        assert max_co_idx_1 < num_counties, f"Invalid county index: {max_co_idx_1} >= {num_counties}"
        assert max_co_idx_2 < num_counties, f"Invalid county index: {max_co_idx_2} >= {num_counties}"
        print(f"  ✓ County -> County edges: valid")
    
    # Save graph
    print("\n" + "=" * 80)
    print("Saving Graph")
    print("=" * 80)
    torch.save(data, HETERO_GRAPH_PT)
    print(f"Saved graph to: {HETERO_GRAPH_PT}")
    
    # ---------------------------------------------------------------------
    # Create splits
    # ---------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("Creating Train/Val/Test Splits")
    print("=" * 80)
    
    train_data, val_data, test_data = split_edges_transductive(
        data,
        edge_type=('datacenter', 'located_in', 'county'),
        rev_edge_type=('county', 'rev_located_in', 'datacenter'),
        neg_sampling_ratio=1.0,
        train_ratio=0.7,
        val_ratio=0.1,
        test_ratio=0.2,
        seed=42,
    )
    
    # Save splits
    print("\n" + "=" * 80)
    print("Saving Splits")
    print("=" * 80)
    
    splits_dict = {
        'train': train_data,
        'val': val_data,
        'test': test_data,
        'metadata': {
            'neg_sampling_ratio': 1.0,
            'train_ratio': 0.7,
            'val_ratio': 0.1,
            'test_ratio': 0.2,
            'seed': 42,
            'edge_type': ('datacenter', 'located_in', 'county'),
            'num_train_edges': train_data['datacenter', 'located_in', 'county'].edge_label.shape[0],
            'num_val_edges': val_data['datacenter', 'located_in', 'county'].edge_label.shape[0],
            'num_test_edges': test_data['datacenter', 'located_in', 'county'].edge_label.shape[0],
        }
    }
    
    torch.save(splits_dict, HETERO_SPLITS_PT)
    print(f"Saved splits to: {HETERO_SPLITS_PT}")
    print(f"  Metadata: {splits_dict['metadata']}")
    
    # Verify node_mappings.json exists
    print("\n" + "=" * 80)
    print("Verifying Node Mappings")
    print("=" * 80)
    if MAPPINGS_JSON.exists():
        print(f"✓ Node mappings found at: {MAPPINGS_JSON}")
        with open(MAPPINGS_JSON, "r") as f:
            mappings = json.load(f)
        print(f"  Counties: {len(mappings['county']['id_to_idx']):,}")
        print(f"  Datacenters: {len(mappings['datacenter']['id_to_idx']):,}")
        print(f"  Powerplants: {len(mappings['powerplant']['id_to_idx']):,}")
    else:
        print(f"⚠ Warning: Node mappings not found at: {MAPPINGS_JSON}")
        print("  (This should have been created by build_edges.py)")
    
    print("\n" + "=" * 80)
    print("✅ Graph and splits generation complete!")
    print("=" * 80)
    print(f"\nGenerated files:")
    print(f"  - {HETERO_GRAPH_PT}")
    print(f"  - {HETERO_SPLITS_PT}")
    print(f"  - {MAPPINGS_JSON} (created by build_edges.py)")
    print("=" * 80)

