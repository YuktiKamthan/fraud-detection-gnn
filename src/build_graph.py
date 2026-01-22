import pandas as pd
import torch
from torch_geometric.data import HeteroData
import numpy as np
from sklearn.preprocessing import LabelEncoder
import hashlib

def hash_feature(value):
    """Convert string to numeric hash"""
    return int(hashlib.md5(str(value).encode()).hexdigest(), 16) % 10000

# Load data
df_claimants = pd.read_csv('../data/claimants.csv')
df_claims = pd.read_csv('../data/claims.csv')

print("Building fraud detection graph...")
print(f"Claimants: {len(df_claimants)}, Claims: {len(df_claims)}")

# ============================================
# Step 1: Create Node Features
# ============================================

# CLAIMANT FEATURES (850 nodes)
claimant_features = []
for _, row in df_claimants.iterrows():
    features = [
        hash_feature(row['address']) / 10000.0,      # Normalize to 0-1
        hash_feature(row['phone']) / 10000.0,
        hash_feature(row['bank_account']) / 10000.0,
    ]
    claimant_features.append(features)

claimant_x = torch.tensor(claimant_features, dtype=torch.float)
claimant_y = torch.tensor(df_claimants['is_fraud'].values, dtype=torch.long)

print(f"Claimant features shape: {claimant_x.shape}")

# CLAIM FEATURES (1000 nodes)
claim_features = []
for _, row in df_claims.iterrows():
    features = [
        row['claim_amount'] / 15000.0,  # Normalize amount
        hash_feature(row['vehicle_vin']) / 10000.0,
    ]
    claim_features.append(features)

claim_x = torch.tensor(claim_features, dtype=torch.float)
claim_y = torch.tensor(df_claims['is_fraud'].values, dtype=torch.long)

print(f"Claim features shape: {claim_x.shape}")

# REPAIR SHOP FEATURES
shops = df_claims['repair_shop'].unique()
shop_to_idx = {shop: idx for idx, shop in enumerate(shops)}
shop_features = [[shop_to_idx[shop] / len(shops)] for shop in shops]
shop_x = torch.tensor(shop_features, dtype=torch.float)

print(f"Repair shop nodes: {len(shops)}")

# ============================================
# Step 2: Create Edges
# ============================================

# Edge: Claimant -> Claim (filed)
claimant_to_idx = {cid: idx for idx, cid in enumerate(df_claimants['claimant_id'])}
claim_to_idx = {cid: idx for idx, cid in enumerate(df_claims['claim_id'])}

claimant_claim_edges = []
for _, row in df_claims.iterrows():
    src = claimant_to_idx[row['claimant_id']]
    dst = claim_to_idx[row['claim_id']]
    claimant_claim_edges.append([src, dst])

claimant_claim_edge_index = torch.tensor(claimant_claim_edges, dtype=torch.long).t()

# Edge: Claim -> Repair Shop (serviced_by)
claim_shop_edges = []
for _, row in df_claims.iterrows():
    src = claim_to_idx[row['claim_id']]
    dst = shop_to_idx[row['repair_shop']]
    claim_shop_edges.append([src, dst])

claim_shop_edge_index = torch.tensor(claim_shop_edges, dtype=torch.long).t()

print(f"Claimant->Claim edges: {claimant_claim_edge_index.shape[1]}")
print(f"Claim->Shop edges: {claim_shop_edge_index.shape[1]}")

# ============================================
# Step 3: Build PyTorch Geometric HeteroData
# ============================================

data = HeteroData()

# Add nodes
data['claimant'].x = claimant_x
data['claimant'].y = claimant_y

data['claim'].x = claim_x
data['claim'].y = claim_y

data['shop'].x = shop_x

# Add edges
# Add edges (bidirectional for message passing)
data['claimant', 'filed', 'claim'].edge_index = claimant_claim_edge_index
data['claim', 'filed_by', 'claimant'].edge_index = claimant_claim_edge_index.flip([0])

data['claim', 'serviced_by', 'shop'].edge_index = claim_shop_edge_index
data['shop', 'services', 'claim'].edge_index = claim_shop_edge_index.flip([0])

print("\n✅ Graph built successfully!")


print(data)

# Save
torch.save(data, '../data/fraud_graph.pt')
print("\n✅ Graph saved to data/fraud_graph.pt")