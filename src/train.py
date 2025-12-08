"""Training utilities for optimizing datacenter placement models."""

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

import scipy.sparse as sp
import torch
from torch.optim import Adam
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch_geometric.data import Data, DataLoader
from torch_geometric.transforms import RandomNodeSplit

from .models import CountyGCN


@dataclass
class TrainingConfig:
    in_channels: int
    hidden_channels: int = 64
    dropout: float = 0.2
    lr: float = 1e-3
    weight_decay: float = 1e-5
    patience: int = 10
    max_epochs: int = 200
    device: str = "cpu"
    checkpoint_dir: Path = Path("checkpoints")


class Trainer:
    """Encapsulates the training/evaluation loop for CountyGCN models."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)
        self.model = CountyGCN(
            in_channels=config.in_channels,
            hidden_channels=config.hidden_channels,
            dropout=config.dropout,
        ).to(self.device)
        self.optimizer = Adam(self.model.parameters(), lr=config.lr, weight_decay=config.weight_decay)
        self.scheduler = ReduceLROnPlateau(self.optimizer, patience=5, factor=0.5)
        self.criterion = torch.nn.CrossEntropyLoss()  # Changed from MSELoss for classification
        self.config.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def fit(self, train_loader: DataLoader, val_loader: Optional[DataLoader] = None) -> None:
        best_val_loss = float("inf")
        patience_counter = 0

        for epoch in range(1, self.config.max_epochs + 1):
            train_loss = self._train_epoch(train_loader)
            val_loss = self._evaluate(val_loader) if val_loader is not None else train_loss
            self.scheduler.step(val_loss)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                self._save_checkpoint(epoch, val_loss)
            else:
                patience_counter += 1

            if patience_counter >= self.config.patience:
                break

    def _train_epoch(self, loader: DataLoader) -> float:
        self.model.train()
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            # CountyGCN takes (x, edge_index) not edge_weight
            preds = self.model(batch.x, batch.edge_index)
            loss = self.criterion(preds, batch.y)
            loss.backward()
            self.optimizer.step()
            total_loss += float(loss.item()) * batch.num_graphs
        return total_loss / max(1, len(loader.dataset))

    @torch.no_grad()
    def _evaluate(self, loader: Optional[DataLoader]) -> float:
        if loader is None:
            return 0.0
        self.model.eval()
        total_loss = 0.0
        for batch in loader:
            batch = batch.to(self.device)
            preds = self.model(batch.x, batch.edge_index)
            loss = self.criterion(preds, batch.y)
            total_loss += float(loss.item()) * batch.num_graphs
        return total_loss / max(1, len(loader.dataset))

    def _save_checkpoint(self, epoch: int, val_loss: float) -> None:
        checkpoint_path = self.config.checkpoint_dir / f"epoch_{epoch:03d}_loss_{val_loss:.4f}.pt"
        torch.save(self.model.state_dict(), checkpoint_path)


def train_model(
    dataset: Iterable[Data],
    config: TrainingConfig,
    val_split: float = 0.2,
    batch_size: int = 32,
) -> Trainer:
    """
    Convenience wrapper to train on an in-memory dataset.
    
    If dataset contains a single graph, splits nodes into train/val.
    If dataset contains multiple graphs, splits graphs into train/val.
    """
    data_list = list(dataset)
    
    # Handle single graph case: split nodes instead of graphs
    if len(data_list) == 1:
        data = data_list[0]
        # Add train/val masks to the graph
        transform = RandomNodeSplit(split='train_rest', num_val=val_split, num_test=0.0)
        data = transform(data)
        
        # For single graph, we train on the whole graph but use masks for evaluation
        # Create a simple trainer that handles node-level splitting
        trainer = Trainer(config)
        
        # Custom training loop for single graph with node masks
        best_val_loss = float("inf")
        patience_counter = 0
        
        for epoch in range(1, config.max_epochs + 1):
            # Training
            trainer.model.train()
            trainer.optimizer.zero_grad()
            data = data.to(trainer.device)
            logits = trainer.model(data.x, data.edge_index)
            loss = trainer.criterion(logits[data.train_mask], data.y[data.train_mask])
            loss.backward()
            trainer.optimizer.step()
            
            # Validation
            trainer.model.eval()
            with torch.no_grad():
                val_logits = trainer.model(data.x, data.edge_index)
                val_loss = trainer.criterion(val_logits[data.val_mask], data.y[data.val_mask]).item()
            
            trainer.scheduler.step(val_loss)
            
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                trainer._save_checkpoint(epoch, val_loss)
            else:
                patience_counter += 1
            
            if patience_counter >= config.patience:
                print(f"Early stopping at epoch {epoch}")
                break
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}/{config.max_epochs} | Train Loss: {loss.item():.4f} | Val Loss: {val_loss:.4f}")
        
        return trainer
    else:
        # Multiple graphs: split by graphs
        split_idx = int((1 - val_split) * len(data_list))
        train_data = data_list[:split_idx]
        val_data = data_list[split_idx:]

        train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
        val_loader = DataLoader(val_data, batch_size=batch_size)

        trainer = Trainer(config)
        trainer.fit(train_loader, val_loader)
        return trainer


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CountyGCN on processed datasets")
    parser.add_argument(
        "--graph",
        type=Path,
        help="Path to saved graph .pt file (alternative to --features/--adjacency)",
    )
    parser.add_argument("--features", type=Path, help="Path to processed feature CSV")
    parser.add_argument(
        "--adjacency",
        type=Path,
        help="Path to sparse adjacency matrix stored as .npz",
    )
    parser.add_argument(
        "--target-column",
        type=str,
        default="label",
        help="Column name containing suitability labels",
    )
    parser.add_argument(
        "--val-split",
        type=float,
        default=0.2,
        help="Fraction of samples used for validation",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Mini-batch size for training",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cpu",
        help="Torch device identifier (e.g. cpu, cuda, cuda:1)",
    )
    parser.add_argument(
        "--hidden",
        type=int,
        default=64,
        help="Number of hidden channels in the GCN",
    )
    parser.add_argument(
        "--dropout",
        type=float,
        default=0.2,
        help="Dropout probability",
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=1e-3,
        help="Learning rate",
    )
    parser.add_argument(
        "--weight-decay",
        type=float,
        default=1e-5,
        help="L2 regularization strength",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=Path("checkpoints"),
        help="Directory to store model checkpoints",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=200,
        help="Maximum number of training epochs",
    )
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early stopping patience (epochs without improvement)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Load graph from saved file if provided, otherwise construct from features/adjacency
    if args.graph:
        graph = torch.load(args.graph)
        print(f"Loaded graph from {args.graph}")
        print(f"  Nodes: {graph.num_nodes}, Features: {graph.num_node_features}, Edges: {graph.num_edges}")
    elif args.features and args.adjacency:
        from .datasets import load_county_features, build_undirected_adjacency, build_graph_from_adjacency
        import pandas as pd
        
        features_df = load_county_features(args.features)
        adjacency = sp.load_npz(args.adjacency)
        
        # Drop ID columns and target to get features
        id_columns = ['county_fips', 'county_name', 'state_abbr']
        feature_columns = [c for c in features_df.columns if c not in id_columns + [args.target_column]]
        node_features = features_df[feature_columns]
        
        graph = build_graph_from_adjacency(node_features, adjacency)
        graph.y = torch.tensor(features_df[args.target_column].values, dtype=torch.long)
        print(f"Constructed graph from features and adjacency")
    else:
        raise ValueError("Must provide either --graph or both --features and --adjacency")

    config = TrainingConfig(
        in_channels=graph.num_node_features,
        hidden_channels=args.hidden,
        dropout=args.dropout,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        max_epochs=args.max_epochs,
        device=args.device,
        checkpoint_dir=args.checkpoint_dir,
    )

    trainer = train_model([graph], config=config, val_split=args.val_split, batch_size=args.batch_size)
    print("Training complete. Best checkpoint stored in", config.checkpoint_dir.resolve())


if __name__ == "__main__":
    main()
