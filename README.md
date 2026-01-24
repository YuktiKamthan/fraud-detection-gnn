# Fraud Detection using Graph Neural Networks

A production-ready fraud detection system using Graph Neural Networks (GNNs) to identify insurance fraud rings through network pattern analysis.

## 🎯 Project Overview

This system uses heterogeneous Graph Neural Networks to detect insurance fraud by analyzing relationships between claimants, claims, and repair shops. Unlike traditional ML approaches that analyze claims in isolation, GNNs capture network patterns typical of coordinated fraud rings.

**Key Achievement:** 98.8% accuracy with 100% fraud recall on test data.

## 🏗️ Architecture

```
User Request → FastAPI → GNN Model → Graph Analysis → Fraud Detection
                  ↓
              AWS EC2 (m7i-flex.large)
                  ↓
         CloudWatch Monitoring
```

### System Components

- **Graph Structure:** Heterogeneous graph with 3 node types
  - 850 claimant nodes
  - 1,000 claim nodes
  - 70 repair shop nodes
  - 4,000 edges (bidirectional message passing)

- **GNN Architecture:**
  - 2-layer GraphSAGE convolutions
  - Heterogeneous graph conversion with mean aggregation
  - 34,564 trainable parameters
  - Class-weighted cross-entropy loss

- **API Layer:** FastAPI with 5 endpoints
  - Health checks
  - Single prediction
  - Batch inference
  - Statistics

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 98.8% |
| Precision | 81.8% |
| Recall | 100% |
| F1 Score | 90.0% |

**Why 100% Recall Matters:** In fraud detection, catching all fraudulent cases is critical. The model successfully identifies every fraud ring while maintaining high precision.

## 🚀 Deployment

### AWS Infrastructure

- **Compute:** EC2 m7i-flex.large (2 vCPU, 8GB RAM)
- **Region:** us-east-2 (Ohio)
- **Monitoring:** CloudWatch with CPU utilization alarms
- **Security:** VPC with security groups (ports 22, 80, 8000)

### API Endpoints

**Base URL:** `http://3.143.214.160:8000`

```bash
# Health check
GET /health

# Get dataset statistics
GET /stats

# Predict single claimant
POST /predict
{
  "name": "John Doe",
  "address": "123 Main St",
  "phone": "555-0100",
  "bank_account": "ACC_12345"
}

# Batch prediction
POST /predict_batch
```

## 🛠️ Technology Stack

**Machine Learning:**
- PyTorch 2.0.0
- PyTorch Geometric 2.3.0
- scikit-learn 1.6.1

**API & Deployment:**
- FastAPI 0.128.0
- Uvicorn 0.39.0
- Docker (containerization)

**Data Processing:**
- Pandas 2.3.3
- NumPy 1.24.0
- NetworkX 3.2.1

**Cloud:**
- AWS EC2
- AWS CloudWatch
- Docker Hub

## 📁 Project Structure

```
fraud-detection-gnn/
├── data/
│   ├── generate_data.py      # Synthetic fraud dataset generation
│   ├── claimants.csv         # Generated claimant data
│   └── claims.csv            # Generated claims data
├── src/
│   ├── build_graph.py        # Graph construction
│   ├── model.py              # GNN architecture
│   ├── train.py              # Training pipeline
│   └── api.py                # FastAPI application
├── notebooks/
│   └── visualize_graph.py    # Graph visualization
├── Dockerfile                # Container configuration
├── requirements.txt          # Python dependencies
└── README.md
```

## 🔧 Local Setup

### Prerequisites
- Python 3.9+
- pip

### Installation

```bash
# Clone repository
git clone https://github.com/YOUR_USERNAME/fraud-detection-gnn.git
cd fraud-detection-gnn

# Install dependencies
pip install -r requirements.txt

# Generate synthetic data
cd data
python generate_data.py

# Build graph
cd ../src
python build_graph.py

# Train model
python train.py

# Start API
python api.py
```

### Docker Deployment

```bash
# Build image
docker build -t fraud-detection-gnn .

# Run container
docker run -d -p 8000:8000 fraud-detection-gnn

# Test
curl http://localhost:8000/health
```

## 📈 How It Works

### 1. Graph Construction

The system models insurance claims as a heterogeneous graph:

- **Nodes:** Claimants, Claims, Repair Shops
- **Edges:** 
  - `claimant → claim` (filed)
  - `claim → shop` (serviced_by)
  - Reverse edges for bidirectional message passing

### 2. Feature Engineering

- **Claimant features:** Hashed address, phone, bank account
- **Claim features:** Normalized amount, vehicle VIN hash
- **Shop features:** Normalized shop ID

### 3. GNN Architecture

```python
Input Features → GraphSAGE Conv → ReLU → Dropout
                       ↓
              GraphSAGE Conv → ReLU → Dropout
                       ↓
              Linear Classifier → Softmax
                       ↓
              Fraud Prediction
```

### 4. Message Passing

The GNN aggregates information from neighbors:
- Claims learn from their claimants and repair shops
- Claimants learn from all their claims
- Shops learn from all claims they serviced

This enables detection of fraud patterns like:
- Multiple claimants using the same repair shop
- Claimants sharing addresses/phone numbers
- Coordinated claim timing

## 🎓 Use Cases

**Interview Talking Points:**

1. **Graph ML in Production:**
   - "Deployed heterogeneous GNN with 98.8% accuracy"
   - "Handles 850-node graphs with 4,000 edges in real-time"
   - "Used GraphSAGE for efficient neighborhood aggregation"

2. **MLOps:**
   - "Complete ML pipeline: data generation → training → deployment"
   - "Dockerized application deployed on AWS EC2"
   - "CloudWatch monitoring with automated alerts"

3. **System Design:**
   - "FastAPI for low-latency inference (<100ms)"
   - "Batch processing for dataset-wide fraud detection"
   - "Scalable architecture supporting distributed deployment"

## 🔍 Key Learnings

1. **Graph structures reveal hidden patterns:** Traditional ML missed fraud rings that GNNs detected through relationship analysis
2. **Class imbalance handling:** Weighted loss function essential for rare fraud events (5.88% fraud rate)
3. **Message passing depth:** 2 layers optimal - deeper networks caused oversmoothing
4. **Production considerations:** CPU inference sufficient for real-time predictions on this graph size

## 🚧 Future Improvements

- [ ] Add temporal features (claim timing patterns)
- [ ] Implement attention mechanisms for interpretable predictions
- [ ] Deploy with auto-scaling based on request load
- [ ] Add model versioning and A/B testing
- [ ] Integrate with real insurance claim databases
- [ ] Add explainability module (GNNExplainer)

## 📝 License

MIT License

## 👤 Author

**Yukti Kamthan**
- MS Information Systems (AI & Business Analytics) - Florida International University
- 9+ years software engineering experience
- Specializing in ML Engineering and Graph Neural Networks

## 🙏 Acknowledgments

- Synthetic data generation inspired by real fraud patterns
- GraphSAGE architecture from "Inductive Representation Learning on Large Graphs" (Hamilton et al.)
- PyTorch Geometric community for excellent documentation
