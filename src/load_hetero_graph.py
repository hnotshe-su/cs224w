"""
load_hetero_graph.py

Load heterogeneous graph data and construct PyTorch Geometric HeteroData object.

Loads edges and features created by build_edges.py and build_features.py,
constructs a HeteroData object, and applies ToUndirected transform.
"""

import json
import numpy as np
import torch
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
