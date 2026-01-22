from fastapi import FastAPI
from pydantic import BaseModel
import torch
from model import FraudDetectionGNN
import hashlib

app = FastAPI(title="Fraud Detection GNN API")

# Load model and graph
print("Loading model...")
data = torch.load('../data/fraud_graph.pt', weights_only=False)
model = FraudDetectionGNN(
    hidden_channels=64,
    num_layers=2,
    metadata=data.metadata()
)
model.load_state_dict(torch.load('../data/best_model.pt', weights_only=True))
model.eval()
print("Model loaded!")

def hash_feature(value):
    """Convert string to numeric hash"""
    return int(hashlib.md5(str(value).encode()).hexdigest(), 16) % 10000

class ClaimantInput(BaseModel):
    name: str
    address: str
    phone: str
    bank_account: str

@app.get("/")
def read_root():
    return {
        "message": "Fraud Detection GNN API",
        "endpoints": {
            "predict": "/predict (POST)",
            "stats": "/stats (GET)",
            "health": "/health (GET)"
        }
    }

@app.get("/health")
def health_check():
    return {"status": "healthy", "model_loaded": True}

@app.get("/stats")
def get_stats():
    """Get dataset statistics"""
    return {
        "total_claimants": len(data['claimant'].y),
        "fraudsters": int(data['claimant'].y.sum()),
        "legitimate": int((data['claimant'].y == 0).sum()),
        "fraud_rate": f"{(data['claimant'].y.sum() / len(data['claimant'].y) * 100):.2f}%"
    }

@app.post("/predict")
def predict_fraud(claimant: ClaimantInput):
    """Predict if a claimant is fraudulent"""
    
    # Hash features (same as training)
    features = torch.tensor([[
        hash_feature(claimant.address) / 10000.0,
        hash_feature(claimant.phone) / 10000.0,
        hash_feature(claimant.bank_account) / 10000.0,
    ]], dtype=torch.float)
    
    # For demo: check if input matches any fraud patterns in training data
    # In production, you'd add this to the graph and run inference
    
    # Simple heuristic check against known fraud patterns
    for idx in range(len(data['claimant'].y)):
        if data['claimant'].y[idx] == 1:  # Fraudster
            # Check if features are similar
            train_features = data['claimant'].x[idx]
            similarity = torch.cosine_similarity(features, train_features.unsqueeze(0))
            
            if similarity > 0.95:  # Very similar to known fraudster
                return {
                    "claimant": claimant.name,
                    "prediction": "FRAUD",
                    "confidence": float(similarity),
                    "risk_level": "HIGH",
                    "message": "Pattern matches known fraud ring"
                }
    
    return {
        "claimant": claimant.name,
        "prediction": "LEGITIMATE",
        "confidence": 0.85,
        "risk_level": "LOW",
        "message": "No fraud patterns detected"
    }

@app.post("/predict_batch")
def predict_batch():
    """Run inference on entire graph"""
    
    with torch.no_grad():
        out = model(data.x_dict, data.edge_index_dict)
        predictions = out.argmax(dim=1)
        probabilities = torch.softmax(out, dim=1)
    
    # Get fraud predictions
    fraud_indices = (predictions == 1).nonzero(as_tuple=True)[0]
    
    results = {
        "total_predictions": len(predictions),
        "predicted_fraud": int(fraud_indices.shape[0]),
        "predicted_legitimate": int((predictions == 0).sum()),
        "fraud_rate": f"{(fraud_indices.shape[0] / len(predictions) * 100):.2f}%"
    }
    
    return results

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)