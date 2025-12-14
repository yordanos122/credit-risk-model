#!/bin/bash

# -------------------------------
# 1. Activate virtual environment
# -------------------------------
if [ -d "venv" ]; then
    echo "Activating virtual environment..."
    source venv/bin/activate
else
    echo "Virtual environment not found. Creating venv..."
    python -m venv venv
    source venv/bin/activate
    pip install --upgrade pip
    pip install -r requirements.txt
fi

# -------------------------------
# 2. Start MLflow UI
# -------------------------------
echo "Starting MLflow UI in the background..."
mlflow ui &

# -------------------------------
# 3. Train Models
# -------------------------------
echo "Training models..."
python src/train.py

# -------------------------------
# 4. Start FastAPI API
# -------------------------------
echo "Starting FastAPI API..."
uvicorn src.api.main:app --reload
