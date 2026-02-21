"""FastAPI application for real-time fraud detection scoring."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from typing import Optional
import sys
import os

# Ensure src is on path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from fraud_detection import (
    detect_upi_fraud,
    detect_debitcard_fraud,
    detect_creditcard_fraud,
    detect_imps_fraud
)

from log_utils import log_transaction
from metrics_tracker import get_tracker
from logging_config import get_logger
from fastapi.staticfiles import StaticFiles


logger = get_logger(__name__)

app = FastAPI(
    title="AI Bank Fraud Detection API",
    description="Real-time fraud detection for UPI, Debit Card, Credit Card, and IMPS transactions.",
    version="1.0.0"
)

# mount frontend folder so index.html is served at /dashboard
app.mount("/dashboard", StaticFiles(directory=os.path.join(os.path.dirname(__file__), "frontend")), name="dashboard")


class Transaction(BaseModel):
    """Transaction data model."""
    amount: float = Field(..., description="Transaction amount")
    time: Optional[float] = Field(0.0, description="Transaction timestamp (seconds)")
    v1: Optional[float] = Field(0.0, description="V1 feature")
    v2: Optional[float] = Field(0.0, description="V2 feature")
    v3: Optional[float] = Field(0.0, description="V3 feature")
    v4: Optional[float] = Field(0.0, description="V4 feature")
    v5: Optional[float] = Field(0.0, description="V5 feature")
    # Add remaining V features as optional with defaults
    v6: Optional[float] = Field(0.0, description="V6 feature")
    v7: Optional[float] = Field(0.0, description="V7 feature")
    v8: Optional[float] = Field(0.0, description="V8 feature")
    v9: Optional[float] = Field(0.0, description="V9 feature")
    v10: Optional[float] = Field(0.0, description="V10 feature")
    v11: Optional[float] = Field(0.0, description="V11 feature")
    v12: Optional[float] = Field(0.0, description="V12 feature")
    v13: Optional[float] = Field(0.0, description="V13 feature")
    v14: Optional[float] = Field(0.0, description="V14 feature")
    v15: Optional[float] = Field(0.0, description="V15 feature")
    v16: Optional[float] = Field(0.0, description="V16 feature")
    v17: Optional[float] = Field(0.0, description="V17 feature")
    v18: Optional[float] = Field(0.0, description="V18 feature")
    v19: Optional[float] = Field(0.0, description="V19 feature")
    v20: Optional[float] = Field(0.0, description="V20 feature")
    v21: Optional[float] = Field(0.0, description="V21 feature")
    v22: Optional[float] = Field(0.0, description="V22 feature")
    v23: Optional[float] = Field(0.0, description="V23 feature")
    v24: Optional[float] = Field(0.0, description="V24 feature")
    v25: Optional[float] = Field(0.0, description="V25 feature")
    v26: Optional[float] = Field(0.0, description="V26 feature")
    v27: Optional[float] = Field(0.0, description="V27 feature")
    v28: Optional[float] = Field(0.0, description="V28 feature")
    
    # optional categorical information
    location: Optional[str] = Field(None, description="Location of transaction, e.g. city or country")
    ip_address: Optional[str] = Field(None, description="IP address used")
    channel: Optional[str] = Field(None, description="Payment channel")
    transaction_type: Optional[str] = Field(None, description="Type label, e.g. 'upi'")


class ScoringResponse(BaseModel):
    """Response model for fraud scoring."""
    transaction_type: str
    is_fraud: bool
    message: str


def transaction_to_dict(txn: Transaction) -> dict:
    """Convert Transaction model to dict expected by detectors."""
    result = {}
    for i in range(1, 29):
        result[f"V{i}"] = getattr(txn, f"v{i}", 0.0)
    result["Amount"] = txn.amount
    result["Time"] = txn.time
    # include optional categorical fields if provided
    if txn.location is not None:
        result["Location"] = txn.location
    if txn.ip_address is not None:
        result["IP Address"] = txn.ip_address
    if txn.channel is not None:
        result["Channel"] = txn.channel
    if txn.transaction_type is not None:
        result["TransactionType"] = txn.transaction_type
    return result


@app.get("/")
def root():
    return {"name": "Fraud Detection API", "endpoints": ["/score/...", "/dashboard"]}


@app.get("/")
def read_root():
    """Root endpoint."""
    return {
        "name": "AI Bank Fraud Detection API",
        "version": "1.0.0",
        "endpoints": [
            "/docs - API documentation",
            "/score/upi - Score UPI transaction",
            "/score/debit - Score Debit transaction",
            "/score/creditcard - Score Credit Card transaction",
            "/score/imps - Score IMPS transaction"
        ]
    }


@app.post("/score/upi", response_model=ScoringResponse)
def score_upi(txn: Transaction):
    """Score a UPI transaction for fraud."""
    try:
        txn_dict = transaction_to_dict(txn)
        is_fraud = detect_upi_fraud(txn_dict)
        
        # Log prediction to metrics and store raw transaction
        tracker = get_tracker()
        tracker.log_prediction("UPI", txn.amount, is_fraud)
        # also keep a detailed log for offline analysis
        log_transaction("UPI", txn_dict, is_fraud)
        logger.info(f"UPI prediction: is_fraud={is_fraud}, amount={txn.amount}")
        
        return ScoringResponse(
            transaction_type="UPI",
            is_fraud=is_fraud,
            message="Fraud detected" if is_fraud else "Transaction appears normal"
        )
    except Exception as e:
        logger.error(f"Error scoring UPI transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/debit", response_model=ScoringResponse)
def score_debit(txn: Transaction):
    """Score a Debit Card transaction for fraud."""
    try:
        txn_dict = transaction_to_dict(txn)
        is_fraud = detect_debitcard_fraud(txn_dict)
        
        # Log prediction to metrics and store raw transaction
        tracker = get_tracker()
        tracker.log_prediction("DEBIT_CARD", txn.amount, is_fraud)
        log_transaction("DEBIT_CARD", txn_dict, is_fraud)
        logger.info(f"Debit Card prediction: is_fraud={is_fraud}, amount={txn.amount}")
        
        return ScoringResponse(
            transaction_type="DEBIT_CARD",
            is_fraud=is_fraud,
            message="Fraud detected" if is_fraud else "Transaction appears normal"
        )
    except Exception as e:
        logger.error(f"Error scoring Debit Card transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/creditcard", response_model=ScoringResponse)
def score_creditcard(txn: Transaction):
    """Score a Credit Card transaction for fraud."""
    try:
        txn_dict = transaction_to_dict(txn)
        is_fraud = detect_creditcard_fraud(txn_dict)
        
        # Log prediction to metrics and store raw transaction
        tracker = get_tracker()
        tracker.log_prediction("CREDIT_CARD", txn.amount, is_fraud)
        log_transaction("CREDIT_CARD", txn_dict, is_fraud)
        logger.info(f"Credit Card prediction: is_fraud={is_fraud}, amount={txn.amount}")
        
        return ScoringResponse(
            transaction_type="CREDIT_CARD",
            is_fraud=is_fraud,
            message="Fraud detected" if is_fraud else "Transaction appears normal"
        )
    except Exception as e:
        logger.error(f"Error scoring Credit Card transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/imps", response_model=ScoringResponse)
def score_imps(txn: Transaction):
    """Score an IMPS transaction for fraud."""
    try:
        txn_dict = transaction_to_dict(txn)
        is_fraud = detect_imps_fraud(txn_dict)
        
        # Log prediction to metrics and store raw transaction
        tracker = get_tracker()
        tracker.log_prediction("IMPS", txn.amount, is_fraud)
        log_transaction("IMPS", txn_dict, is_fraud)
        logger.info(f"IMPS prediction: is_fraud={is_fraud}, amount={txn.amount}")
        
        return ScoringResponse(
            transaction_type="IMPS",
            is_fraud=is_fraud,
            message="Fraud detected" if is_fraud else "Transaction appears normal"
        )
    except Exception as e:
        logger.error(f"Error scoring IMPS transaction: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/score/batch")
def score_batch(transactions: list[dict]):
    """Score multiple transactions in batch."""
    results = []
    for txn in transactions:
        txn_type = txn.get("type", "upi").lower()
        amount = txn.get("amount", 0.0)
        
        try:
            transaction = Transaction(amount=amount)
            
            if txn_type == "upi":
                result = score_upi(transaction)
            elif txn_type == "debit":
                result = score_debit(transaction)
            elif txn_type == "creditcard":
                result = score_creditcard(transaction)
            elif txn_type == "imps":
                result = score_imps(transaction)
            else:
                result = {"error": f"Unknown transaction type: {txn_type}"}
            
            results.append(result)
        except Exception as e:
            logger.error(f"Error in batch scoring: {e}")
            results.append({"error": str(e)})
    
    return {"results": results}


@app.get("/metrics")
def get_metrics():
    """Get daily metrics summary."""
    tracker = get_tracker()
    stats = tracker.get_daily_stats()
    logger.info("Metrics requested")
    return {
        "status": "success",
        "metrics": stats
    }


@app.get("/metrics/recent")
def get_recent_predictions(limit: int = 10):
    """Get recent predictions."""
    tracker = get_tracker()
    recent = tracker.get_recent_predictions(limit)
    logger.info(f"Retrieved {len(recent)} recent predictions")
    return {
        "status": "success",
        "recent_predictions": recent
    }


@app.get("/drift/check")
def check_model_drift():
    """Check for model drift."""
    tracker = get_tracker()
    drift_info = tracker.check_drift()
    
    if drift_info["status"] == "drift_detected":
        logger.warning("Model drift detected via API endpoint")
    
    return {
        "status": "success",
        "drift_detection": drift_info
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
