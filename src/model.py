import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv, to_hetero
from torch_geometric.data import HeteroData
import torch.nn as nn

class GNN(torch.nn.Module):
    def __init__(self, hidden_channels, num_layers=2):
        super().__init__()
        
        # We'll convert this to heterogeneous later
        self.convs = torch.nn.ModuleList()
        
        # First layer
        self.convs.append(SAGEConv((-1, -1), hidden_channels))
        
        # Hidden layers
        for _ in range(num_layers - 1):
            self.convs.append(SAGEConv((-1, -1), hidden_channels))
        
        # Final classifier (for claimants only)
        self.classifier = nn.Linear(hidden_channels, 2)  # Binary: fraud or not
    
    def forward(self, x, edge_index):
        # Message passing through graph
        for conv in self.convs:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=0.5, training=self.training)
        
        return x

class FraudDetectionGNN(torch.nn.Module):
    def __init__(self, hidden_channels=64, num_layers=2, metadata=None):
        super().__init__()
        
        # Create base GNN
        self.gnn = GNN(hidden_channels, num_layers)
        
        # Convert to heterogeneous graph
        self.gnn = to_hetero(self.gnn, metadata, aggr='mean')
        
        # Classifier for claimants
        self.classifier = nn.Linear(hidden_channels, 2)
    
    def forward(self, x_dict, edge_index_dict):
        # Run GNN
        x_dict = self.gnn(x_dict, edge_index_dict)
        
        # Classify only claimants
        claimant_embeddings = x_dict['claimant']
        logits = self.classifier(claimant_embeddings)
        
        return logits

if __name__ == "__main__":
    # Test the model
    data = torch.load('../data/fraud_graph.pt', weights_only=False)
    
    model = FraudDetectionGNN(
        hidden_channels=64,
        num_layers=2,
        metadata=data.metadata()
    )
    
    print("Model created successfully!")
    
    # Test forward pass FIRST (initializes lazy parameters)
    model.eval()
    with torch.no_grad():
        out = model(data.x_dict, data.edge_index_dict)
        print(f"Output shape: {out.shape}")
    
    # NOW count parameters (after initialization)
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    print("✅ Model working!")