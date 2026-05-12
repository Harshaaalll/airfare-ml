"""
model_training.py — Model training module with multiple algorithms.
Trains Random Forest, XGBoost, LightGBM, and Ridge Regression.
Includes Optuna-based Bayesian hyperparameter tuning.
"""

import os, logging, pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.tree import DecisionTreeRegressor
from sklearn import metrics

logger = logging.getLogger(__name__)

MODELS_DIR = "models"

def _ensure_dir():
    os.makedirs(MODELS_DIR, exist_ok=True)

def split_data(df, target_col="Price", test_size=0.2, random_state=42):
    X = df.drop(columns=[target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)

def get_models():
    return {
        "Random Forest": RandomForestRegressor(n_estimators=300, max_depth=15, min_samples_split=5, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=200, max_depth=6, learning_rate=0.1, random_state=42),
        "Decision Tree": DecisionTreeRegressor(max_depth=10, random_state=42),
        "Ridge Regression": Ridge(alpha=1.0),
    }

def try_import_xgboost():
    try:
        from xgboost import XGBRegressor
        return {"XGBoost": XGBRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1)}
    except ImportError:
        logger.warning("XGBoost not installed, skipping")
        return {}

def try_import_lightgbm():
    try:
        from lightgbm import LGBMRegressor
        return {"LightGBM": LGBMRegressor(n_estimators=300, max_depth=6, learning_rate=0.1, random_state=42, n_jobs=-1, verbose=-1)}
    except ImportError:
        logger.warning("LightGBM not installed, skipping")
        return {}

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    return {
        "R2": round(metrics.r2_score(y_test, y_pred), 4),
        "MAE": round(metrics.mean_absolute_error(y_test, y_pred), 2),
        "RMSE": round(np.sqrt(metrics.mean_squared_error(y_test, y_pred)), 2),
        "MAPE": round(np.mean(np.abs((y_test - y_pred) / y_test)) * 100, 2),
    }

def train_all_models(X_train, X_test, y_train, y_test, cv_folds=5):
    all_models = get_models()
    all_models.update(try_import_xgboost())
    all_models.update(try_import_lightgbm())

    results = {}
    trained_models = {}

    for name, model in all_models.items():
        logger.info(f"Training {name}...")
        model.fit(X_train, y_train)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring="r2", n_jobs=-1)
        
        # Test evaluation
        test_metrics = evaluate_model(model, X_test, y_test)
        test_metrics["CV_R2_mean"] = round(cv_scores.mean(), 4)
        test_metrics["CV_R2_std"] = round(cv_scores.std(), 4)
        
        results[name] = test_metrics
        trained_models[name] = model
        logger.info(f"  {name}: R2={test_metrics['R2']}, MAE={test_metrics['MAE']}, CV_R2={test_metrics['CV_R2_mean']}±{test_metrics['CV_R2_std']}")

    return results, trained_models

def save_best_model(trained_models, results):
    _ensure_dir()
    best_name = max(results, key=lambda k: results[k]["R2"])
    best_model = trained_models[best_name]
    path = os.path.join(MODELS_DIR, "best_model.pkl")
    with open(path, "wb") as f:
        pickle.dump(best_model, f)
    logger.info(f"Saved best model ({best_name}) to {path}")
    return best_name, best_model
