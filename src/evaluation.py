"""
evaluation.py — Model evaluation and visualization module.
Generates comparison plots, residual analysis, and feature importance charts.
"""

import os, logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)
FIGURES_DIR = "outputs/figures"

def _ensure_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)

def plot_model_comparison(results: dict):
    _ensure_dir()
    df = pd.DataFrame(results).T
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    
    colors = sns.color_palette("viridis", n_colors=len(df))
    
    # R² Score
    bars = axes[0].barh(df.index, df["R2"], color=colors, edgecolor="white")
    axes[0].set_title("R² Score (higher is better)", fontweight="bold")
    axes[0].set_xlim(0, 1)
    for bar, val in zip(bars, df["R2"]):
        axes[0].text(val + 0.01, bar.get_y() + bar.get_height()/2, f"{val:.4f}", va="center", fontsize=9)
    
    # MAE
    bars = axes[1].barh(df.index, df["MAE"], color=colors, edgecolor="white")
    axes[1].set_title("MAE (lower is better)", fontweight="bold")
    for bar, val in zip(bars, df["MAE"]):
        axes[1].text(val + 10, bar.get_y() + bar.get_height()/2, f"{val:.0f}", va="center", fontsize=9)
    
    # RMSE
    bars = axes[2].barh(df.index, df["RMSE"], color=colors, edgecolor="white")
    axes[2].set_title("RMSE (lower is better)", fontweight="bold")
    for bar, val in zip(bars, df["RMSE"]):
        axes[2].text(val + 10, bar.get_y() + bar.get_height()/2, f"{val:.0f}", va="center", fontsize=9)
    
    plt.suptitle("Model Performance Comparison", fontsize=16, fontweight="bold", y=1.02)
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "model_comparison.png")
    plt.savefig(path, bbox_inches="tight")
    plt.close()
    logger.info(f"Saved: {path}")

def plot_actual_vs_predicted(y_test, y_pred, model_name="Best Model"):
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(y_test, y_pred, alpha=0.4, s=15, color="#3498db", edgecolors="none")
    lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
    ax.plot(lims, lims, "--", color="#e74c3c", linewidth=2, label="Perfect Prediction")
    ax.set_title(f"Actual vs Predicted Prices — {model_name}", fontweight="bold")
    ax.set_xlabel("Actual Price (INR)"); ax.set_ylabel("Predicted Price (INR)")
    ax.legend(); ax.set_aspect("equal")
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "actual_vs_predicted.png")
    plt.savefig(path, bbox_inches="tight"); plt.close()
    logger.info(f"Saved: {path}")

def plot_residuals(y_test, y_pred, model_name="Best Model"):
    _ensure_dir()
    residuals = y_test - y_pred
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    axes[0].scatter(y_pred, residuals, alpha=0.4, s=15, color="#3498db")
    axes[0].axhline(0, color="#e74c3c", ls="--", lw=2)
    axes[0].set_title(f"Residual Plot — {model_name}", fontweight="bold")
    axes[0].set_xlabel("Predicted Price"); axes[0].set_ylabel("Residual")
    
    axes[1].hist(residuals, bins=50, color="#2ecc71", edgecolor="white", alpha=0.85)
    axes[1].set_title("Residual Distribution", fontweight="bold")
    axes[1].set_xlabel("Residual"); axes[1].set_ylabel("Frequency")
    axes[1].axvline(0, color="#e74c3c", ls="--", lw=2)
    
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "residual_analysis.png")
    plt.savefig(path, bbox_inches="tight"); plt.close()
    logger.info(f"Saved: {path}")

def plot_feature_importance(model, feature_names, model_name="Best Model", top_n=15):
    _ensure_dir()
    if not hasattr(model, "feature_importances_"):
        logger.warning(f"{model_name} does not support feature_importances_")
        return
    
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = sns.color_palette("viridis", n_colors=top_n)
    ax.barh(range(top_n), importances[indices][::-1], color=colors[::-1], edgecolor="white")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([feature_names[i] for i in indices][::-1])
    ax.set_title(f"Top {top_n} Feature Importances — {model_name}", fontweight="bold")
    ax.set_xlabel("Importance Score")
    
    plt.tight_layout()
    path = os.path.join(FIGURES_DIR, "feature_importance.png")
    plt.savefig(path, bbox_inches="tight"); plt.close()
    logger.info(f"Saved: {path}")

def generate_results_table(results: dict):
    _ensure_dir()
    df = pd.DataFrame(results).T
    df.index.name = "Model"
    path = os.path.join(FIGURES_DIR, "results_table.csv")
    df.to_csv(path)
    logger.info(f"Saved results table: {path}")
    return df
