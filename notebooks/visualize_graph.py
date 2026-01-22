import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

# Load data
df_claimants = pd.read_csv('../data/claimants.csv')
df_claims = pd.read_csv('../data/claims.csv')

# Take just ONE fraud ring to visualize
fraud_ring = df_claimants[df_claimants['bank_account'] == 'ACC_FRAUD_000']
print(f"Fraud ring members: {fraud_ring['claimant_id'].tolist()}")

# Get claims from this fraud ring
fraud_claims = df_claims[df_claims['claimant_id'].isin(fraud_ring['claimant_id'])]
print(f"Total claims from this ring: {len(fraud_claims)}")

# Build a small graph
G = nx.Graph()

# Add nodes with types
for _, claimant in fraud_ring.iterrows():
    G.add_node(claimant['claimant_id'], node_type='claimant', color='red')

for _, claim in fraud_claims.iterrows():
    G.add_node(claim['claim_id'], node_type='claim', color='yellow')
    G.add_node(claim['repair_shop'], node_type='shop', color='green')

# Add edges (relationships)
for _, claim in fraud_claims.iterrows():
    # Claimant filed claim
    G.add_edge(claim['claimant_id'], claim['claim_id'], relationship='filed')
    # Claim serviced by shop
    G.add_edge(claim['claim_id'], claim['repair_shop'], relationship='serviced_by')

# Visualize
plt.figure(figsize=(14, 10))
pos = nx.spring_layout(G, k=2, iterations=50)

# Get node colors
node_colors = [G.nodes[node].get('color', 'gray') for node in G.nodes()]

# Draw
nx.draw_networkx_nodes(G, pos, node_color=node_colors, node_size=800, alpha=0.9)
nx.draw_networkx_labels(G, pos, font_size=8, font_weight='bold')
nx.draw_networkx_edges(G, pos, width=2, alpha=0.5)

# Legend
red_patch = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='red', markersize=10, label='Claimants (Fraudsters)')
yellow_patch = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='yellow', markersize=10, label='Claims')
green_patch = plt.Line2D([0], [0], marker='o', color='w', markerfacecolor='green', markersize=10, label='Repair Shops')
plt.legend(handles=[red_patch, yellow_patch, green_patch], loc='upper left')

plt.title("Fraud Ring Network Graph\n(Notice: 5 claimants → many claims → same 2 shops)", fontsize=14, fontweight='bold')
plt.axis('off')
plt.tight_layout()
plt.savefig('fraud_ring_graph.png', dpi=150, bbox_inches='tight')
print("\n✅ Graph saved to notebooks/fraud_ring_graph.png")
plt.show()
