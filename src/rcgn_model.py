"""
rcgn_model.py

Heterogeneous RGCN model for link prediction on datacenter-county edges.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import HeteroConv, GCNConv, SAGEConv
from torch_geometric.data import HeteroData
from typing import Dict, Tuple, Optional


class LinkPredictor(nn.Module):
    """Small MLP scoring function for (src, dst) pairs."""

    def __init__(self, hidden_dim: int):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, src_emb, dst_emb):
        """
        Args:
            src_emb: Source node embeddings [num_edges, hidden_dim]
            dst_emb: Destination node embeddings [num_edges, hidden_dim]
        
        Returns:
            logits: Edge scores [num_edges]
        """
        # src_emb, dst_emb: [num_edges, hidden_dim]
        z = torch.cat([src_emb, dst_emb], dim=-1)
        logits = self.mlp(z).view(-1)  # [num_edges]
        return logits


class DotProductPredictor(nn.Module):
    """Simple dot product scoring function for (src, dst) pairs."""

    def forward(self, src_emb, dst_emb):
        """
        Args:
            src_emb: Source node embeddings [num_edges, hidden_dim]
            dst_emb: Destination node embeddings [num_edges, hidden_dim]
        
        Returns:
            logits: Edge scores [num_edges]
        """
        # Simple dot product: (src_emb * dst_emb).sum(dim=-1)
        logits = (src_emb * dst_emb).sum(dim=-1)  # [num_edges]
        return logits


class HeteroRGCNEncoder(nn.Module):
    """
    Heterogeneous RGCN encoder for learning node embeddings.
    
    Uses HeteroConv wrapper with GCNConv layers for each edge type.
    Supports different input dimensions per node type with initial
    linear projections.
    """

    def __init__(
        self,
        metadata: Tuple,
        in_dims: Dict[str, int],
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.5,
    ):
        """
        Args:
            metadata: Tuple of (node_types, edge_types) from HeteroData.metadata()
            in_dims: Dict mapping node type names to input feature dimensions
            hidden_dim: Hidden dimension size
            num_layers: Number of RGCN layers
            dropout: Dropout probability
        """
        super().__init__()
        self.metadata = metadata
        self.in_dims = in_dims
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.dropout = dropout
        
        node_types, edge_types = metadata
        
        # Initial linear projections for each node type (to handle different input dims)
        self.input_projs = nn.ModuleDict()
        for node_type in node_types:
            if node_type in in_dims:
                self.input_projs[node_type] = nn.Linear(in_dims[node_type], hidden_dim)
            else:
                # If not specified, assume it matches hidden_dim
                self.input_projs[node_type] = nn.Identity()
        
        # RGCN layers
        self.convs = nn.ModuleList()
        for _ in range(num_layers):
            # Create a HeteroConv with appropriate conv layer for each edge type
            conv_dict = {}
            for edge_type in edge_types:
                src_type, _, dst_type = edge_type
                # For bipartite edges (src != dst), use SAGEConv which supports bipartite message passing
                # For homogeneous edges (src == dst), use GCNConv
                if src_type == dst_type:
                    # Homogeneous edge: use GCNConv with self-loops
                    conv_dict[edge_type] = GCNConv(hidden_dim, hidden_dim, add_self_loops=True)
                else:
                    # Bipartite edge: use SAGEConv which supports bipartite message passing
                    conv_dict[edge_type] = SAGEConv(hidden_dim, hidden_dim, aggr='mean')
            
            self.convs.append(HeteroConv(conv_dict, aggr='sum'))
    
    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
    ) -> Dict[str, torch.Tensor]:
        """
        Args:
            x_dict: Dict mapping node types to their feature tensors
            edge_index_dict: Dict mapping edge types to their edge indices
        
        Returns:
            z_dict: Dict mapping node types to their embeddings
        """
        # Project input features to hidden dimension
        z_dict = {}
        for node_type, x in x_dict.items():
            if node_type in self.input_projs:
                z_dict[node_type] = self.input_projs[node_type](x)
            else:
                z_dict[node_type] = x
        
        # Apply RGCN layers
        for i, conv in enumerate(self.convs):
            # Message passing
            z_dict = conv(z_dict, edge_index_dict)
            
            # Apply activation and dropout (except for last layer, we'll apply activation)
            for node_type in z_dict.keys():
                z_dict[node_type] = F.relu(z_dict[node_type])
                if i < len(self.convs) - 1:  # Apply dropout except on last layer
                    z_dict[node_type] = F.dropout(
                        z_dict[node_type], p=self.dropout, training=self.training
                    )
        
        return z_dict


class DatacenterCountyRGCNLP(nn.Module):
    """
    Full model:
    - HeteroRGCNEncoder -> node embeddings
    - LinkPredictor -> scores for (datacenter, county) edges
    """

    def __init__(
        self,
        metadata: Tuple,
        in_dims: Dict[str, int],
        hidden_dim: int = 32,
        num_layers: int = 2,
        dropout: float = 0.5,
        edge_type: tuple = ("datacenter", "located_in", "county"),
        predictor_type: str = 'mlp',
    ):
        """
        Args:
            metadata: Tuple of (node_types, edge_types) from HeteroData.metadata()
            in_dims: Dict mapping node type names to input feature dimensions
            hidden_dim: Hidden dimension size (default: 32)
            num_layers: Number of RGCN layers (default: 2)
            dropout: Dropout probability (default: 0.5)
            edge_type: Target edge type for link prediction
            predictor_type: Type of predictor to use ('mlp' or 'dot', default: 'mlp')
        """
        super().__init__()
        self.edge_type = edge_type
        self.encoder = HeteroRGCNEncoder(
            metadata=metadata,
            in_dims=in_dims,
            hidden_dim=hidden_dim,
            num_layers=num_layers,
            dropout=dropout,
        )
        # Choose predictor type
        if predictor_type == 'dot':
            self.link_pred = DotProductPredictor()
        elif predictor_type == 'mlp':
            self.link_pred = LinkPredictor(hidden_dim)
        else:
            raise ValueError(f"Unknown predictor_type: {predictor_type}. Must be 'mlp' or 'dot'.")

    def forward(self, data: HeteroData) -> torch.Tensor:
        """
        Args:
            data: HeteroData split (train/val/test)
                  Must contain:
                    - data.x_dict
                    - data.edge_index_dict
                    - data[edge_type].edge_label_index

        Returns:
            logits: [num_supervision_edges] (pre-sigmoid)
        """
        x_dict = data.x_dict
        edge_index_dict = data.edge_index_dict
        edge_label_index = data[self.edge_type].edge_label_index  # [2, num_edges]

        # 1) Encode all nodes
        z_dict = self.encoder(x_dict, edge_index_dict)

        # 2) Gather embeddings for (datacenter, county) pairs we want to score
        src_type, _, dst_type = self.edge_type
        src_idx = edge_label_index[0]  # datacenter indices
        dst_idx = edge_label_index[1]  # county indices

        src_emb = z_dict[src_type][src_idx]
        dst_emb = z_dict[dst_type][dst_idx]

        # 3) Score edges
        logits = self.link_pred(src_emb, dst_emb)
        return logits
