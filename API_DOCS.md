# FastAPI Fraud Detection Service

## Overview

The FastAPI service provides **real-time fraud detection** for bank transactions via HTTP REST endpoints.

Supported transaction types:
- **UPI** (Unified Payments Interface)  
- **Debit Card**
- **Credit Card**
- **IMPS** (Immediate Payment Service)

---

## Running the API

### Option 1: Using the batch script (Windows)
```powershell
.\run_api.bat
```

### Option 2: Manual startup
```powershell
# Activate virtual environment
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Start the server
python -m uvicorn src.api:app --reload --host 0.0.0.0 --port 8000
```

---

## API Documentation

Once the server is running, visit:
- **Interactive API Docs**: http://localhost:8000/docs (Swagger UI)
- **Alternative Docs**: http://localhost:8000/redoc (ReDoc)

---

## Endpoints

### 1. Root
```
GET /
```
Returns API information and available endpoints.

**Response:**
```json
{
  "name": "AI Bank Fraud Detection API",
  "version": "1.0.0",
  "endpoints": [...]
}
```

---

### 2. Score UPI Transaction
```
POST /score/upi
```

**Request Body:**
```json
{
  "amount": 50.0,
  "time": 0.0,
  "v1": 0.0,
  "v2": 0.0,
  ... (v3 through v28) ...
  "v28": 0.0
}
```

**Response:**
```json
{
  "transaction_type": "UPI",
  "is_fraud": false,
  "message": "Transaction appears normal"
}
```

---

### 3. Score Debit Card Transaction
```
POST /score/debit
```

**Request/Response:** Same structure as UPI, with `transaction_type: "DEBIT_CARD"`

---

### 4. Score Credit Card Transaction
```
POST /score/creditcard
```

**Request/Response:** Same structure as UPI, with `transaction_type: "CREDIT_CARD"`

---

### 5. Score IMPS Transaction
```
POST /score/imps
```

**Request/Response:** Same structure as UPI, with `transaction_type: "IMPS"`

---

### 6. Batch Scoring
```
POST /score/batch
```

**Request Body:**
```json
[
  {
    "type": "upi",
    "amount": 50.0
  },
  {
    "type": "creditcard",
    "amount": 100.0
  }
]
```

**Response:**
```json
{
  "results": [
    {
      "transaction_type": "UPI",
      "is_fraud": false,
      "message": "Transaction appears normal"
    },
    ...
  ]
}
```

---

### 7. Daily Metrics Summary
```
GET /metrics
```
Returns aggregated statistics about predictions made today.

**Response Example:**
```json
{
  "status": "success",
  "metrics": {
    "total_predictions": 10,
    "fraud_count": 2,
    "fraud_rate_percent": 20.0,
    "by_transaction_type": { ... }
  }
}
```

---

### 8. Recent Predictions
```
GET /metrics/recent?limit=5
```
Retrieves the most recent `limit` predictions (default 10 if not provided).

**Response Example:**
```json
{
  "status": "success",
  "recent_predictions": [
    {"timestamp": "...", "transaction_type": "UPI", "amount": 50.0, "is_fraud": false},
    ...
  ]
}
```

---

### 9. Model Drift Check
```
GET /drift/check
```
Basic drift detection comparing recent vs historical fraud rates.

**Response Example:**
```json
{
  "status": "success",
  "drift_detection": {
    "status": "normal",
    "recent_fraud_rate": 0.1,
    "historical_fraud_rate": 0.08,
    "drift_magnitude": 0.02,
    "threshold": 0.1
  }
}
```

---

## Example Requests

### Using curl

#### Score a UPI transaction
```bash
curl -X POST "http://localhost:8000/score/upi" \
  -H "Content-Type: application/json" \
  -d "{
    \"amount\": 50.0,
    \"time\": 0.0,
    \"v1\": 0.0,
    \"v2\": 0.0,
    \"v3\": 0.0,
    \"v4\": 0.0,
    \"v5\": 0.0,
    \"v6\": 0.0,
    \"v7\": 0.0,
    \"v8\": 0.0,
    \"v9\": 0.0,
    \"v10\": 0.0,
    \"v11\": 0.0,
    \"v12\": 0.0,
    \"v13\": 0.0,
    \"v14\": 0.0,
    \"v15\": 0.0,
    \"v16\": 0.0,
    \"v17\": 0.0,
    \"v18\": 0.0,
    \"v19\": 0.0,
    \"v20\": 0.0,
    \"v21\": 0.0,
    \"v22\": 0.0,
    \"v23\": 0.0,
    \"v24\": 0.0,
    \"v25\": 0.0,
    \"v26\": 0.0,
    \"v27\": 0.0,
    \"v28\": 0.0
  }"
```

#### Using Python requests
```python
import requests

url = "http://localhost:8000/score/upi"
payload = {
    "amount": 50.0,
    "time": 0.0,
    "v1": 0.0, "v2": 0.0, "v3": 0.0, "v4": 0.0, "v5": 0.0,
    "v6": 0.0, "v7": 0.0, "v8": 0.0, "v9": 0.0, "v10": 0.0,
    "v11": 0.0, "v12": 0.0, "v13": 0.0, "v14": 0.0, "v15": 0.0,
    "v16": 0.0, "v17": 0.0, "v18": 0.0, "v19": 0.0, "v20": 0.0,
    "v21": 0.0, "v22": 0.0, "v23": 0.0, "v24": 0.0, "v25": 0.0,
    "v26": 0.0, "v27": 0.0, "v28": 0.0
}

response = requests.post(url, json=payload)
print(response.json())
```

---

## Testing

Run all tests (including API tests):
```powershell
venv\Scripts\python -m pytest tests/ -v
```

Run only API tests:
```powershell
venv\Scripts\python -m pytest tests/test_api.py -v
```

---

## Architecture

The API loads the **best tuned model** (`models/tuned_best_model.pkl`) which uses:
- **Algorithm**: HistGradientBoosting classifier
- **ROC AUC Score**: 0.9817
- **Features**: V1–V28 (PCA-transformed), plus engineered features (log amount, hour-of-day)

---

## Future Enhancements

- Add authentication (API keys, OAuth)
- Implement rate limiting
- Add detailed logging and monitoring
- Deploy to cloud (AWS, GCP, Azure)
- Add model versioning endpoint
- Collect feedback for continuous retraining

---

## Support

For issues or questions, refer to the main project README.
