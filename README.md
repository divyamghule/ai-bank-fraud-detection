# AI Bank Fraud Detection

This project provides an **AI/ML-powered fraud detection system** for bank transactions. It supports multiple transaction types (UPI, Debit Card, Credit Card, IMPS) with real-time scoring via both CLI and REST API.

## Features

✅ **Multiple Transaction Types**: UPI, Debit Card, Credit Card, IMPS  
✅ **Tuned ML Model**: HistGradientBoosting (ROC AUC 0.9817)  
✅ **REST API**: FastAPI service for real-time scoring  
✅ **CLI Tool**: Command-line interface for batch scoring  
✅ **Comprehensive Tests**: 12+ unit tests covering all components  
✅ **Feature Engineering**: Log-transformed amounts, hour-of-day features  

## Structure

```
ai bank froad deaction/
├── src/
│   ├── fraud_detection/          # Fraud detection modules
│   │   ├── __init__.py
│   │   ├── upimodule.py
│   │   ├── debitcardmodule.py
│   │   ├── creditcardmodule.py
│   │   ├── impsmodule.py
│   │   └── feature_utils.py
│   ├── api.py                     # FastAPI application
│   ├── main.py                    # CLI entry point
│   ├── model_training.py          # Basic training script
│   └── train_compare.py           # Model comparison
│   └── tune_model.py              # Hyperparameter tuning
├── models/                        # Trained models
│   ├── tuned_best_model.pkl       # Best model (HistGB)
│   └── best_model.pkl
├── data/
│   └── creditcard.csv             # Training dataset
├── tests/                         # Unit tests
├── requirements.txt               # Python dependencies
├── API_DOCS.md                    # API documentation
└── run_api.bat                    # API startup script (Windows)
```

## Quick Start

### 1. Setup Environment
```powershell
# Create virtual environment
python -m venv venv

# Activate
.\venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Train Model (Optional)
```powershell
# Train and compare multiple models
python src\train_compare.py

# Or run hyperparameter tuning
python src\tune_model.py
```

### 3a. Use CLI
```powershell
# Score a UPI transaction
python src\main.py score --type upi --amount 50

# Score a credit card transaction
python src\main.py score --type creditcard --amount 100

# Score IMPS transaction
python src\main.py score --type imps --amount 150

# View monitoring metrics
python src\main.py metrics          # daily stats
python src\main.py metrics --recent 5
python src\main.py metrics --drift

# Run automated retraining pipeline (uses `data/labeled_feedback.csv` by default)
python src\main.py retrain
```

### 3b. Use REST API
```powershell
# Start the API server
python -m uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

# Visit: http://localhost:8000/docs for interactive documentation
# Dashboard:
# http://localhost:8000/dashboard/index.html  (shows metrics + drift alerts)
```

### 4. Run Tests
```powershell
# Run all tests
pytest -v

# Run specific test file
pytest tests/test_api.py -v
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/` | GET | API info |
| `/score/upi` | POST | Score UPI transaction |
| `/score/debit` | POST | Score Debit Card transaction |
| `/score/creditcard` | POST | Score Credit Card transaction |
| `/score/imps` | POST | Score IMPS transaction |
| `/score/batch` | POST | Score multiple transactions |
| `/metrics` | GET | Daily metrics summary from tracker |
| `/metrics/recent` | GET | Recent predictions (limit via query param) |
| `/drift/check` | GET | Basic model drift check |
| `/docs` | GET | Interactive API documentation (Swagger) |

See [API_DOCS.md](API_DOCS.md) for detailed endpoint documentation and examples.

## Model Performance

**Trained Model**: HistGradientBoosting Classifier  
**Training Data**: Kaggle Credit Card Fraud Dataset (284,807 transactions)  
**ROC AUC Score**: 0.9817  
**Average Precision**: ~0.86  

### Key Metrics
- Precision: High (low false positives)
- Recall: High (catches most fraud)
- Threshold: 0.7 (configurable)

## Next Steps

- [ ] Deploy API to cloud (AWS, GCP, Azure)
- [ ] Add authentication (API keys, OAuth)
- [ ] Implement rate limiting & logging
- [ ] Build monitoring dashboard
- [ ] Set up automated retraining pipeline
- [ ] Add support for more payment methods
- [ ] Incorporate geographic/location features for fraud patterns
- [ ] Create mobile/web frontend

## Usage Examples

*Location-aware scoring* – if your transaction JSON includes `location`,
`ip_address`, `channel` or `transaction_type`, the backend encodes these
and they will be used by the model if it was trained with them. See
`tests/test_location_feature.py` for a minimal example where a logistic
regression model learns to flag the UK location as fraudulent.


### Example 1: Python Client
```python
import requests

url = "http://localhost:8000/score/upi"
payload = {
    "amount": 50.0,
    "time": 0.0,
    "v1": 0.0, "v2": 0.0, ... "v28": 0.0
}

response = requests.post(url, json=payload)
result = response.json()
print(f"Is Fraud: {result['is_fraud']}")
```

### Example 2: CLI
```bash
# Train model
venv\Scripts\python src\train_compare.py

# Score transaction
venv\Scripts\python src\main.py score --type creditcard --amount 100
```

## Technology Stack

- **Python 3.13**
- **Scikit-learn**: Machine learning
- **Pandas**: Data processing
- **FastAPI**: REST API framework
- **Uvicorn**: ASGI server
- **Pytest**: Testing framework

## Requirements

See [requirements.txt](requirements.txt) for full dependency list:
- pandas
- scikit-learn
- pytest
- fastapi
- uvicorn
- httpx

## Testing

```powershell
# Run all tests
pytest tests/ -v --tb=short

# Run specific tests
pytest tests/test_api.py -v
pytest tests/test_fraud_detection.py -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

## Notes

- Models use tuned hyperparameters for optimal performance
- Features are PCA-transformed for security/privacy
- Threshold (0.7) can be adjusted per use case
- API supports batch scoring for high-volume requests

## Support & Documentation

- Full API documentation: [API_DOCS.md](API_DOCS.md)
- Interactive Swagger UI: http://localhost:8000/docs (when API is running)
- CLI help: `python src/main.py --help`

---

**Project Status**: ✅ ~85% Complete  
**Last Updated**: February 2026
