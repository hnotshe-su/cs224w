#!/usr/bin/env python3
"""Quick script to display splits from split_indices.pt and county_graph.pt"""

import torch
from pathlib import Path

# Paths to the files
base_dir = Path(__file__).parent / "data" / "model" / "homogeneous"
split_indices_path = base_dir / "split_indices.pt"
county_graph_path = base_dir / "county_graph.pt"

print("=" * 80)
print("SPLIT INDICES FROM split_indices.pt")
print("=" * 80)

if split_indices_path.exists():
    split_indices = torch.load(split_indices_path, map_location='cpu')
    
    if isinstance(split_indices, dict):
        for key, value in split_indices.items():
            if torch.is_tensor(value):
                print(f"\n{key}:")
                print(f"  Shape: {value.shape}")
                print(f"  Dtype: {value.dtype}")
                print(f"  Size: {len(value)} indices")
                print(f"  Min: {value.min().item()}, Max: {value.max().item()}")
                print(f"  First 10 indices: {value[:10].tolist()}")
                print(f"  Last 10 indices: {value[-10:].tolist()}")
            else:
                print(f"\n{key}: {type(value)} - {value}")
    else:
        print(f"Loaded object type: {type(split_indices)}")
        print(f"Content: {split_indices}")
else:
    print(f"File not found: {split_indices_path}")

print("\n" + "=" * 80)
print("SPLITS FROM county_graph.pt")
print("=" * 80)

if county_graph_path.exists():
    graph = torch.load(county_graph_path, map_location='cpu')
    
    # Check for split masks or indices in the graph
    print(f"\nGraph type: {type(graph)}")
    
    if hasattr(graph, 'train_mask'):
        train_mask = graph.train_mask
        print(f"\ntrain_mask:")
        print(f"  Shape: {train_mask.shape}")
        print(f"  Sum (num nodes): {train_mask.sum().item()}")
        print(f"  Percentage: {100 * train_mask.float().mean().item():.2f}%")
    
    if hasattr(graph, 'val_mask'):
        val_mask = graph.val_mask
        print(f"\nval_mask:")
        print(f"  Shape: {val_mask.shape}")
        print(f"  Sum (num nodes): {val_mask.sum().item()}")
        print(f"  Percentage: {100 * val_mask.float().mean().item():.2f}%")
    
    if hasattr(graph, 'test_mask'):
        test_mask = graph.test_mask
        print(f"\ntest_mask:")
        print(f"  Shape: {test_mask.shape}")
        print(f"  Sum (num nodes): {test_mask.sum().item()}")
        print(f"  Percentage: {100 * test_mask.float().mean().item():.2f}%")
    
    # Check for split indices
    if hasattr(graph, 'train_idx'):
        train_idx = graph.train_idx
        print(f"\ntrain_idx:")
        print(f"  Shape: {train_idx.shape}")
        print(f"  Size: {len(train_idx)} indices")
        print(f"  First 10: {train_idx[:10].tolist()}")
    
    if hasattr(graph, 'val_idx'):
        val_idx = graph.val_idx
        print(f"\nval_idx:")
        print(f"  Shape: {val_idx.shape}")
        print(f"  Size: {len(val_idx)} indices")
        print(f"  First 10: {val_idx[:10].tolist()}")
    
    if hasattr(graph, 'test_idx'):
        test_idx = graph.test_idx
        print(f"\ntest_idx:")
        print(f"  Shape: {test_idx.shape}")
        print(f"  Size: {len(test_idx)} indices")
        print(f"  First 10: {test_idx[:10].tolist()}")
    
    # Print all attributes of the graph
    print(f"\nAll graph attributes:")
    for attr in dir(graph):
        if not attr.startswith('_') and not callable(getattr(graph, attr)):
            value = getattr(graph, attr)
            if not isinstance(value, (int, float, str, bool)) or attr in ['train_mask', 'val_mask', 'test_mask', 'train_idx', 'val_idx', 'test_idx']:
                if attr not in ['train_mask', 'val_mask', 'test_mask', 'train_idx', 'val_idx', 'test_idx']:
                    if torch.is_tensor(value):
                        print(f"  {attr}: tensor with shape {value.shape}")
                    else:
                        print(f"  {attr}: {type(value)}")
else:
    print(f"File not found: {county_graph_path}")

print("\n" + "=" * 80)
