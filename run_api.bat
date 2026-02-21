@echo off
REM Start the FastAPI server for AI Bank Fraud Detection

setlocal enabledelayedexpansion

REM Check if venv exists
if not exist venv (
    echo Virtual environment not found. Creating...
    python -m venv venv
)

REM Activate venv
call venv\Scripts\activate.bat

REM Install dependencies if needed
echo Installing dependencies...
pip install -q -r requirements.txt > nul 2>&1

REM Start the server
echo.
echo Starting AI Bank Fraud Detection API...
echo.
echo Server running at: http://localhost:8000
echo API Documentation: http://localhost:8000/docs
echo.

python -m uvicorn src.api:app --reload --host 0.0.0.0 --port 8000

pause
