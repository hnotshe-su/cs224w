import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GCNConv, GraphNorm, BatchNorm
from torch_geometric.data import Data, DataLoader

class CountyGCN(nn.Module):
    """
    GCN for county-level datacenter placement prediction.
    
    Architecture:
    - Input: 25 normalized features per node (county)
    - 4 GCN layers with residual connections + batch norm
    - Dropout for regularization
    - Binary classification output (suitable / not suitable)
    """
    
    def __init__(
        self,
        in_channels=25,
        hidden_channels=64,
        num_layers=4,
        dropout=0.3,
        use_residual=True,
        use_batch_norm=True,
    ):
        super(CountyGCN, self).__init__()
        
        self.in_channels = in_channels
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.dropout = dropout
        self.use_residual = use_residual
        self.use_batch_norm = use_batch_norm
        
        # Input projection: in_channels -> hidden_channels
        self.input_lin = nn.Linear(in_channels, hidden_channels)
        
        # GCN layers
        self.conv_layers = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        for i in range(num_layers):
            self.conv_layers.append(
                GCNConv(hidden_channels, hidden_channels, improved=True)
            )
            if use_batch_norm:
                self.batch_norms.append(BatchNorm(hidden_channels))
        
        # Output layers
        # Hidden -> 32 -> 2 (binary classification: class 0, class 1)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_channels, 32),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(32, 2),
        )
        
    def forward(self, x, edge_index):
        """
        Args:
            x: Node features [num_nodes, in_channels]
            edge_index: Edge indices [2, num_edges]
        
        Returns:
            logits: [num_nodes, 2] class logits
        """
        # Project input to hidden dimension
        x = self.input_lin(x)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Store for residual connections
        x_initial = x
        
        # Apply GCN layers
        for i, conv in enumerate(self.conv_layers):
            x_prev = x
            
            # GCN convolution
            x = conv(x, edge_index)
            
            # Batch normalization (optional)
            if self.use_batch_norm and i < len(self.batch_norms):
                x = self.batch_norms[i](x)
            
            # ReLU activation
            x = F.relu(x)
            
            # Residual connection (only if dimensions match)
            if self.use_residual and x.shape == x_prev.shape:
                x = x + x_prev
            
            # Dropout
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Output MLP
        out = self.mlp(x)
        
        return out


class GCNTrainer:
    """Training wrapper for the CountyGCN model."""
    
    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu', class_weights=None):
        self.model = model
        self.device = device
        self.model.to(device)
        # Use class weights if provided (for imbalanced datasets)
        if class_weights is not None:
            self.criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
        else:
            self.criterion = nn.CrossEntropyLoss()
        
    def train_epoch(self, data, optimizer):
        """Train for one epoch."""
        self.model.train()
        optimizer.zero_grad()
        
        # Forward pass
        logits = self.model(data.x.to(self.device), data.edge_index.to(self.device))
        loss = self.criterion(logits, data.y.to(self.device))
        
        # Backward pass
        loss.backward()
        optimizer.step()
        
        return loss.item()
    
    @torch.no_grad()
    def evaluate(self, data, mask=None):
        """Evaluate model on data (optionally on a subset via mask)."""
        self.model.eval()
        
        logits = self.model(data.x.to(self.device), data.edge_index.to(self.device))
        
        if mask is not None:
            logits = logits[mask]
            y = data.y[mask]
        else:
            y = data.y
        
        loss = self.criterion(logits, y.to(self.device))
        pred = logits.argmax(dim=1)
        acc = (pred == y.to(self.device)).float().mean().item()
        
        return loss.item(), acc


# Example usage
if __name__ == "__main__":
    # Hyperparameters
    in_channels = 25  # Your normalized feature count
    hidden_channels = 64
    num_layers = 4
    dropout = 0.3
    learning_rate = 0.01
    epochs = 100
    
    # Create model
    model = CountyGCN(
        in_channels=in_channels,
        hidden_channels=hidden_channels,
        num_layers=num_layers,
        dropout=dropout,
        use_residual=True,
        use_batch_norm=True,
    )
    
    # Example: create dummy data
    # In practice, load from your normalized CSV
    num_nodes = 3000  # ~3000 US counties
    num_edges = 50000  # Depends on your graph construction
    
    x = torch.randn(num_nodes, in_channels)
    edge_index = torch.randint(0, num_nodes, (2, num_edges))
    y = torch.randint(0, 2, (num_nodes,))
    
    data = Data(x=x, edge_index=edge_index, y=y)
    
    # Train
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=5e-4)
    trainer = GCNTrainer(model)
    
    for epoch in range(epochs):
        loss = trainer.train_epoch(data, optimizer)
        if (epoch + 1) % 10 == 0:
            val_loss, val_acc = trainer.evaluate(data)
            print(f"Epoch {epoch+1}/{epochs} | Loss: {loss:.4f} | Val Acc: {val_acc:.4f}")