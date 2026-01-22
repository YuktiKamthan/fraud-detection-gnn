import torch
import torch.nn.functional as F
from torch_geometric.loader import NeighborLoader
from model import FraudDetectionGNN
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import numpy as np

# Load graph
data = torch.load('../data/fraud_graph.pt', weights_only=False)

print("=== Fraud Detection GNN Training ===")
print(f"Total claimants: {data['claimant'].y.shape[0]}")
print(f"Fraudsters: {data['claimant'].y.sum().item()}")
print(f"Legitimate: {(data['claimant'].y == 0).sum().item()}")

# Split data: 60% train, 20% val, 20% test
num_claimants = data['claimant'].y.shape[0]
indices = torch.randperm(num_claimants)

train_size = int(0.6 * num_claimants)
val_size = int(0.2 * num_claimants)

train_mask = torch.zeros(num_claimants, dtype=torch.bool)
val_mask = torch.zeros(num_claimants, dtype=torch.bool)
test_mask = torch.zeros(num_claimants, dtype=torch.bool)

train_mask[indices[:train_size]] = True
val_mask[indices[train_size:train_size+val_size]] = True
test_mask[indices[train_size+val_size:]] = True

data['claimant'].train_mask = train_mask
data['claimant'].val_mask = val_mask
data['claimant'].test_mask = test_mask

print(f"\nTrain: {train_mask.sum()}, Val: {val_mask.sum()}, Test: {test_mask.sum()}")

# Create model
model = FraudDetectionGNN(
    hidden_channels=64,
    num_layers=2,
    metadata=data.metadata()
)

optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

def train():
    model.train()
    optimizer.zero_grad()
    
    # Forward pass
    out = model(data.x_dict, data.edge_index_dict)
    
    # Loss only on training nodes
    # Add class weights to handle imbalance
    class_counts = torch.bincount(data['claimant'].y[train_mask])
    class_weights = 1.0 / class_counts.float()
    class_weights = class_weights / class_weights.sum()  # Normalize

    loss = F.cross_entropy(
        out[train_mask], 
        data['claimant'].y[train_mask],
        weight=class_weights
    )
    
    loss.backward()
    optimizer.step()
    
    return loss.item()

@torch.no_grad()
def evaluate(mask):
    model.eval()
    out = model(data.x_dict, data.edge_index_dict)
    pred = out.argmax(dim=1)
    
    y_true = data['claimant'].y[mask].cpu().numpy()
    y_pred = pred[mask].cpu().numpy()
    
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, zero_division=0)
    rec = recall_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    
    return acc, prec, rec, f1

# Training loop
print("\n=== Training ===")
best_val_f1 = 0

for epoch in range(1, 51):
    loss = train()
    
    if epoch % 10 == 0:
        train_acc, train_prec, train_rec, train_f1 = evaluate(train_mask)
        val_acc, val_prec, val_rec, val_f1 = evaluate(val_mask)
        
        print(f'Epoch {epoch:02d}, Loss: {loss:.4f}')
        print(f'  Train - Acc: {train_acc:.3f}, F1: {train_f1:.3f}')
        print(f'  Val   - Acc: {val_acc:.3f}, F1: {val_f1:.3f}')
        
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), '../data/best_model.pt')

# Final test evaluation
import os
if os.path.exists('../data/best_model.pt'):
    model.load_state_dict(torch.load('../data/best_model.pt', weights_only=True))
else:
    print("No saved model found, using current model")
test_acc, test_prec, test_rec, test_f1 = evaluate(test_mask)

print("\n=== Final Test Results ===")
print(f"Accuracy:  {test_acc:.3f}")
print(f"Precision: {test_prec:.3f}")
print(f"Recall:    {test_rec:.3f}")
print(f"F1 Score:  {test_f1:.3f}")

print("\n✅ Training complete! Model saved to data/best_model.pt")
