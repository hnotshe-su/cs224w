import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
import numpy as np


class MLP(nn.Module):
    """
    MLP for county-level datacenter placement prediction.
    
    Architecture:
    - Input: Node features (e.g., 25 normalized features per county)
    - Multiple fully connected layers with ReLU and dropout
    - Binary classification output (suitable / not suitable)
    """
    
    def __init__(self, in_channels, hidden_channels=128, out_channels=2, dropout=0.5):
        super().__init__()
        
        # Deeper with residual connections
        self.fc1 = nn.Linear(in_channels, hidden_channels)
        self.bn1 = nn.BatchNorm1d(hidden_channels)
        
        self.fc2 = nn.Linear(hidden_channels, hidden_channels)
        self.bn2 = nn.BatchNorm1d(hidden_channels)
        
        self.fc3 = nn.Linear(hidden_channels, hidden_channels)
        self.bn3 = nn.BatchNorm1d(hidden_channels)
        
        self.fc_out = nn.Linear(hidden_channels, out_channels)
        
        self.dropout = nn.Dropout(dropout)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        """
        Args:
            x: Node features [num_nodes, in_channels]
        
        Returns:
            logits: [num_nodes, out_channels] class logits
        """
        # Block 1
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.dropout(out)
        
        # Block 2 with residual
        identity = out
        out = self.fc2(out)
        out = self.bn2(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = out + identity  # Residual connection
        
        # Block 3 with residual
        identity = out
        out = self.fc3(out)
        out = self.bn3(out)
        out = self.relu(out)
        out = self.dropout(out)
        out = out + identity  # Residual connection
        
        # Output
        out = self.fc_out(out)
        return out

    def predict_proba(self, x):
        """Get probability predictions."""
        self.eval()
        with torch.no_grad():
            logits = self.forward(x)
            probs = F.softmax(logits, dim=1)
        return probs
    
    @staticmethod
    def print_county_features(x, county_idx=0, feature_names=None):
        """
        Print features for one county for verification.
        
        Args:
            x: Node features [num_nodes, in_channels] (tensor or numpy array)
            county_idx: Index of the county to print (default: 0)
            feature_names: Optional list of feature names to display
        """
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        
        if county_idx >= x.shape[0]:
            print(f"Warning: county_idx {county_idx} is out of range. Total counties: {x.shape[0]}")
            county_idx = 0
        
        features = x[county_idx]
        num_features = len(features)
        
        print(f"\n{'='*60}")
        print(f"Features for County {county_idx}")
        print(f"{'='*60}")
        print(f"Number of features: {num_features}")
        print(f"\nFeature values:")
        
        for i, val in enumerate(features):
            feature_name = feature_names[i] if feature_names and i < len(feature_names) else f"Feature_{i}"
            print(f"  {feature_name:20s}: {val:10.6f}")
        
        print(f"\nStatistics:")
        print(f"  Min: {features.min():.6f}")
        print(f"  Max: {features.max():.6f}")
        print(f"  Mean: {features.mean():.6f}")
        print(f"  Std: {features.std():.6f}")
        print(f"{'='*60}\n")


class MLPTrainer:
    """Training wrapper for the MLP model."""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu', class_weights=None):
        self.model = model
        self.device = device
        self.model.to(device)
        # Use class weights if provided (for imbalanced datasets)
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            self.criterion = nn.CrossEntropyLoss()
        
    def train_epoch(self, data, optimizer, train_mask=None):
        """Train for one epoch."""
        self.model.train()
        optimizer.zero_grad()
        
        # Forward pass (MLP only needs node features, not edge_index)
        logits = self.model(data.x.to(self.device))
        
        # Use mask if provided, otherwise use all nodes
        if train_mask is not None:
            loss = self.criterion(logits[train_mask], data.y[train_mask].to(self.device))
        else:
            loss = self.criterion(logits, data.y.to(self.device))
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        return loss.item()
    
    @torch.no_grad()
    def evaluate(self, data, mask=None, return_metrics=False):
        """
        Evaluate model on data (optionally on a subset via mask).
        
        Args:
            data: PyG Data object with x and y
            mask: Optional boolean mask for subset evaluation
            return_metrics: If True, return detailed metrics dict; else return (loss, acc)
        
        Returns:
            If return_metrics=False: (loss, accuracy)
            If return_metrics=True: dict with loss, acc, f1, precision, recall, auroc
        """
        self.model.eval()
        
        logits = self.model(data.x.to(self.device))
        
        if mask is not None:
            logits = logits[mask]
            y = data.y[mask].to(self.device)
        else:
            y = data.y.to(self.device)
        
        loss = self.criterion(logits, y)
        pred = logits.argmax(dim=1)
        acc = (pred == y).float().mean().item()
        
        if not return_metrics:
            return loss.item(), acc
        
        # Compute detailed metrics
        probs = F.softmax(logits, dim=1)
        y_true = y.cpu().numpy()
        y_pred = pred.cpu().numpy()
        y_prob = probs[:, 1].cpu().numpy()
        
        metrics = {
            'loss': loss.item(),
            'acc': acc,
            'f1': f1_score(y_true, y_pred, zero_division=0),
            'precision': precision_score(y_true, y_pred, zero_division=0),
            'recall': recall_score(y_true, y_pred, zero_division=0),
            'auroc': roc_auc_score(y_true, y_prob) if len(np.unique(y_true)) > 1 else 0.0,
        }
        
        return metrics


# Example usage
if __name__ == "__main__":
    from torch_geometric.data import Data
    
    # Hyperparameters
    in_channels = 25  # Your normalized feature count
    hidden_channels = 64
    num_layers = 2
    dropout = 0.5
    learning_rate = 0.01
    epochs = 200
    
    # Create model
    model = MLP(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        out_channels=2,
        num_layers=num_layers,
        dropout=dropout,
    )
    
    # Example: create dummy data
    num_nodes = 3000  # ~3000 US counties
    x = torch.randn(num_nodes, in_channels)
    y = torch.randint(0, 2, (num_nodes,))
    train_mask = torch.rand(num_nodes) < 0.7
    val_mask = ~train_mask & (torch.rand(num_nodes) < 0.5)
    test_mask = ~train_mask & ~val_mask
    
    data = Data(x=x, y=y, train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)
    
    # Print features for one county for verification
    MLP.print_county_features(data.x, county_idx=0)
    
    # Compute class weights
    n_neg = (train_mask & (y == 0)).sum().item()
    n_pos = (train_mask & (y == 1)).sum().item()
    class_weights = torch.tensor([1.0, n_neg / n_pos])
    
    # Train
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    trainer = MLPTrainer(model, class_weights=class_weights)
    
    for epoch in range(epochs):
        loss = trainer.train_epoch(data, optimizer, train_mask=train_mask)
        if (epoch + 1) % 50 == 0:
            val_loss, val_acc = trainer.evaluate(data, mask=val_mask)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {loss:.4f} | Val Acc: {val_acc:.4f}")


