# app.py
# -*- coding: utf-8 -*-

import os
from os.path import join
from typing import List, Dict, Any, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from sklearn.model_selection import train_test_split
from loguru import logger  # <--- NEW

from modules.evaluate import evaluate_performance
from models.models import create_nn_model, train_model, model_predict

DATA_DIR = "data"
MODELS_DIR = "models"

PREPROCESSOR_PATH = join(MODELS_DIR, "preprocessor.pkl")
MODEL_PATH = join(MODELS_DIR, "model_2024_08.pkl")
TARGET_COL = "montant_pret"

# -------------------------------------------------------------------
# Configuration du logger Loguru
# -------------------------------------------------------------------
LOG_DIR = "logs"
os.makedirs(LOG_DIR, exist_ok=True)

logger.add(
    os.path.join(LOG_DIR, "app.log"),
    rotation="10 MB",        # nouveau fichier log tous les 10 Mo
    retention="7 days",      # garder les logs 7 jours
    level="INFO",            # niveau minimum: INFO
    enqueue=True,            # thread-safe
    backtrace=True,
    diagnose=True,
)

app = FastAPI(title="API Prediction Pret")

model = None
preprocessor = None


class PredictRequest(BaseModel):
    data: List[Dict[str, Any]]


class RetrainRequest(BaseModel):
    data: List[Dict[str, Any]]
    epochs: Optional[int] = 40


def load_artifacts():
    """
    Charge le modele et le preprocesseur en memoire au demarrage.
    """
    global model, preprocessor

    logger.info("Loading artifacts: preprocessor and model...")

    try:
        preprocessor = joblib.load(PREPROCESSOR_PATH)
        logger.info("Preprocessor loaded from {}", PREPROCESSOR_PATH)
    except Exception:
        logger.exception("Error loading preprocessor from {}", PREPROCESSOR_PATH)
        preprocessor = None

    try:
        model = joblib.load(MODEL_PATH)
        logger.info("Model loaded from {}", MODEL_PATH)
    except Exception:
        logger.exception("Error loading model from {}", MODEL_PATH)
        model = None


def check_model_ready():
    """
    Verifie que le modele et le preprocesseur sont bien charges.
    """
    if model is None or preprocessor is None:
        logger.error(
            "Model or preprocessor not loaded (model: {}, preprocessor: {})",
            model is not None,
            preprocessor is not None,
        )
        raise HTTPException(
            status_code=500,
            detail="Model or preprocessor not loaded. Check /health."
        )


@app.on_event("startup")
def startup_event():
    logger.info("FastAPI starting up...")
    load_artifacts()
    logger.info("API ready. Startup complete.")


@app.get("/")
def root():
    logger.info("GET / called")
    return {"message": "API Pret OK. See /docs for documentation."}


@app.get("/health")
def health():
    info = {
        "status": "ok",
        "model_loaded": model is not None,
        "preprocessor_loaded": preprocessor is not None,
        "model_path": MODEL_PATH,
    }
    logger.info("GET /health -> {}", info)
    return info


@app.post("/predict")
def predict(request: PredictRequest):
    logger.info("POST /predict called with {} rows", len(request.data) if request.data else 0)
    check_model_ready()

    if not request.data:
        logger.warning("POST /predict called with empty data")
        raise HTTPException(status_code=400, detail="No data provided.")

    df = pd.DataFrame(request.data)
    logger.debug("Predict input DataFrame columns: {}", list(df.columns))

    try:
        X = preprocessor.transform(df)
        logger.debug("Preprocessor transform OK, shape={}", X.shape)
    except Exception as e:
        logger.exception("Preprocessing error in /predict")
        raise HTTPException(status_code=400, detail=f"Preprocessing error: {e}")

    try:
        y_pred = model_predict(model, X)
    except Exception as e:
        logger.exception("Prediction error in /predict")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

    result = {
        "n_samples": len(y_pred),
        "predictions": [float(p) for p in y_pred],
    }
    logger.info("POST /predict OK, returned {} predictions", result["n_samples"])
    return result


@app.post("/retrain")
def retrain(request: RetrainRequest):
    global model

    logger.info(
        "POST /retrain called with {} rows and {} epochs",
        len(request.data) if request.data else 0,
        request.epochs,
    )

    if not request.data:
        logger.warning("POST /retrain called with empty data")
        raise HTTPException(status_code=400, detail="No data provided.")

    df = pd.DataFrame(request.data)
    logger.debug("Retrain input DataFrame columns: {}", list(df.columns))

    if TARGET_COL not in df.columns:
        msg = f"Target column '{TARGET_COL}' missing."
        logger.error("Retrain error: {}", msg)
        raise HTTPException(status_code=400, detail=msg)

    X_raw = df.drop(columns=[TARGET_COL])
    y = df[TARGET_COL].values

    check_model_ready()

    try:
        X_prep = preprocessor.transform(X_raw)
        logger.debug("Preprocessor transform for retrain OK, shape={}", X_prep.shape)
    except Exception as e:
        logger.exception("Preprocessing error in /retrain")
        raise HTTPException(status_code=400, detail=f"Preprocessing error: {e}")

    X_train, X_test, y_train, y_test = train_test_split(
        X_prep, y, test_size=0.2, random_state=42
    )
    logger.info(
        "Data split for retrain: X_train={}, X_test={}",
        X_train.shape,
        X_test.shape,
    )

    input_dim = X_train.shape[1]
    new_model = create_nn_model(input_dim)
    logger.info("New model created for retrain with input_dim={}", input_dim)

    try:
        new_model, hist = train_model(
            new_model,
            X_train,
            y_train,
            X_val=X_test,
            y_val=y_test,
            epochs=request.epochs,
            batch_size=32,
            verbose=0,
        )
    except Exception as e:
        logger.exception("Training error in /retrain")
        raise HTTPException(status_code=500, detail=f"Training error: {e}")

    y_pred_test = model_predict(new_model, X_test)
    perf = evaluate_performance(y_test, y_pred_test)
    logger.info("Retrain finished, test metrics: {}", perf)

    model = new_model

    try:
        joblib.dump(new_model, MODEL_PATH)
        logger.info("New model saved to {}", MODEL_PATH)
    except Exception:
        logger.exception("Error saving model to {}", MODEL_PATH)

    return {
        "message": "New model trained and saved.",
        "metrics": perf,
        "epochs_used": request.epochs,
        "saved_model_path": MODEL_PATH,
    }
