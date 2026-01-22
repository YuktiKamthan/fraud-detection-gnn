import pandas as pd
import numpy as np
from faker import Faker
import random
from datetime import datetime, timedelta
import os

fake = Faker()
Faker.seed(42)
np.random.seed(42)

# Create data directory if it doesn't exist
os.makedirs('data', exist_ok=True)

# ============================================
# PART 1: Generate CLAIMANTS
# ============================================

def create_legitimate_claimants(n=800):
    claimants = []
    for i in range(n):
        claimants.append({
            'claimant_id': f'C_{i:04d}',
            'name': fake.name(),
            'address': fake.address().replace('\n', ', '),
            'phone': fake.phone_number(),
            'bank_account': f'ACC_{random.randint(10000, 99999)}',
            'is_fraud': 0
        })
    return claimants

def create_fraud_rings(start_id=800, n_rings=10, members_per_ring=5):
    claimants = []
    current_id = start_id
    
    for ring in range(n_rings):
        shared_address = fake.address().replace('\n', ', ')
        shared_phone = fake.phone_number()
        shared_bank = f'ACC_FRAUD_{ring:03d}'
        
        for member in range(members_per_ring):
            claimants.append({
                'claimant_id': f'C_{current_id:04d}',
                'name': fake.name(),
                'address': shared_address,
                'phone': shared_phone,
                'bank_account': shared_bank,
                'is_fraud': 1
            })
            current_id += 1
    
    return claimants

# Generate claimants
legitimate = create_legitimate_claimants(800)
fraudsters = create_fraud_rings(start_id=800, n_rings=10, members_per_ring=5)
all_claimants = legitimate + fraudsters
df_claimants = pd.DataFrame(all_claimants)

print(f"Total claimants: {len(df_claimants)}")
print(f"Legitimate: {df_claimants['is_fraud'].value_counts()[0]}")
print(f"Fraudsters: {df_claimants['is_fraud'].value_counts()[1]}")

# ============================================
# PART 2: Generate CLAIMS
# ============================================

def create_legitimate_claims(claimants_df, n_claims=1000):
    claims = []
    claim_id = 0
    
    legit_claimants = claimants_df[claimants_df['is_fraud']==0]['claimant_id'].tolist()
    claimants_filing = random.sample(legit_claimants, min(n_claims, len(legit_claimants)))
    
    for claimant in claimants_filing:
        days_ago = random.randint(1, 730)
        claim_date = datetime.now() - timedelta(days=days_ago)
        
        claims.append({
            'claim_id': f'CLM_{claim_id:05d}',
            'claimant_id': claimant,
            'claim_date': claim_date.strftime('%Y-%m-%d'),
            'claim_amount': random.randint(2000, 8000),
            'repair_shop': f'Shop_{random.randint(1, 50)}',
            'vehicle_vin': f'VIN_{random.randint(10000, 99999)}',
            'claim_type': random.choice(['Rear-end', 'Side-impact', 'Minor collision']),
            'is_fraud': 0
        })
        claim_id += 1
    
    return claims

def create_fraud_claims(claimants_df, claims_per_fraudster=4):
    claims = []
    claim_id = 1000
    
    fraud_claimants = claimants_df[claimants_df['is_fraud']==1]
    fraud_rings = fraud_claimants.groupby('bank_account')['claimant_id'].apply(list).tolist()
    
    for ring_idx, ring_members in enumerate(fraud_rings):
        ring_shops = [f'Shop_FRAUD_{ring_idx}_A', f'Shop_FRAUD_{ring_idx}_B']
        
        for claimant in ring_members:
            for claim_num in range(claims_per_fraudster):
                base_date = datetime.now() - timedelta(days=random.randint(30, 365))
                claim_date = base_date + timedelta(days=random.randint(0, 15))
                
                claims.append({
                    'claim_id': f'CLM_{claim_id:05d}',
                    'claimant_id': claimant,
                    'claim_date': claim_date.strftime('%Y-%m-%d'),
                    'claim_amount': random.randint(6000, 15000),
                    'repair_shop': random.choice(ring_shops),
                    'vehicle_vin': f'VIN_{random.randint(10000, 99999)}',
                    'claim_type': random.choice(['Rear-end', 'Side-impact']),
                    'is_fraud': 1
                })
                claim_id += 1
    
    return claims

# Generate claims
legit_claims = create_legitimate_claims(df_claimants, n_claims=1000)
fraud_claims = create_fraud_claims(df_claimants, claims_per_fraudster=4)
all_claims = legit_claims + fraud_claims
df_claims = pd.DataFrame(all_claims)

print(f"\n--- CLAIMS GENERATED ---")
print(f"Total claims: {len(df_claims)}")
print(f"Legitimate: {df_claims['is_fraud'].value_counts()[0]}")
print(f"Fraudulent: {df_claims['is_fraud'].value_counts()[1]}")

print("\n--- Fraud Pattern Example ---")
fraud_ring_example = df_claims[df_claims['repair_shop'].str.contains('FRAUD_0', na=False)].head(5)
print(fraud_ring_example[['claim_id', 'claimant_id', 'claim_amount', 'repair_shop']])

# Save to CSV
df_claimants.to_csv('data/claimants.csv', index=False)
df_claims.to_csv('data/claims.csv', index=False)
print("\n✅ Data saved to data/claimants.csv and data/claims.csv")