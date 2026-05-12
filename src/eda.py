"""
eda.py — Exploratory Data Analysis and visualization module.
Generates publication-quality plots saved to outputs/figures/.
"""

import os, logging
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

logger = logging.getLogger(__name__)
plt.rcParams.update({"figure.figsize": (12, 6), "figure.dpi": 150, "font.size": 12, "figure.facecolor": "white"})
sns.set_style("whitegrid")
FIGURES_DIR = "outputs/figures"

def _ensure_dir():
    os.makedirs(FIGURES_DIR, exist_ok=True)

def plot_price_distribution(df):
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    axes[0].hist(df["Price"], bins=50, color="#3498db", edgecolor="white", alpha=0.85)
    axes[0].set_title("Distribution of Flight Prices", fontweight="bold")
    axes[0].set_xlabel("Price (INR)"); axes[0].set_ylabel("Frequency")
    axes[0].axvline(df["Price"].mean(), color="#e74c3c", ls="--", label=f'Mean: {df["Price"].mean():,.0f}')
    axes[0].axvline(df["Price"].median(), color="#2ecc71", ls="--", label=f'Median: {df["Price"].median():,.0f}')
    axes[0].legend()
    axes[1].boxplot(df["Price"], vert=True, patch_artist=True, boxprops=dict(facecolor="#3498db", alpha=0.7))
    axes[1].set_title("Price Box Plot", fontweight="bold"); axes[1].set_ylabel("Price (INR)")
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES_DIR, "price_distribution.png"), bbox_inches="tight"); plt.close()

def plot_airline_vs_price(df):
    _ensure_dir()
    fig, ax = plt.subplots(figsize=(14, 6))
    order = df.groupby("Airline")["Price"].median().sort_values().index
    sns.boxplot(data=df, x="Airline", y="Price", order=order, palette="viridis", ax=ax, fliersize=2)
    ax.set_title("Flight Prices by Airline", fontweight="bold"); plt.xticks(rotation=45, ha="right")
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES_DIR, "airline_vs_price.png"), bbox_inches="tight"); plt.close()

def plot_stops_analysis(df):
    _ensure_dir()
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    stops_order = [s for s in ["non-stop","1 stop","2 stops","3 stops","4 stops"] if s in df["Total_Stops"].values]
    colors = ["#27ae60","#3498db","#e67e22","#e74c3c","#8e44ad"]
    sc = df["Total_Stops"].value_counts().reindex(stops_order)
    axes[0].bar(range(len(sc)), sc.values, color=colors[:len(sc)]); axes[0].set_xticks(range(len(sc))); axes[0].set_xticklabels(sc.index)
    axes[0].set_title("Flights by Stops", fontweight="bold")
    sns.boxplot(data=df, x="Total_Stops", y="Price", order=stops_order, palette=colors[:len(stops_order)], ax=axes[1])
    axes[1].set_title("Price by Stops", fontweight="bold")
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES_DIR, "stops_analysis.png"), bbox_inches="tight"); plt.close()

def plot_correlation_heatmap(df):
    _ensure_dir()
    numeric_df = df.select_dtypes(include=[np.number])
    fig, ax = plt.subplots(figsize=(14, 10))
    corr = numeric_df.corr(); mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r", center=0, square=True, ax=ax)
    ax.set_title("Feature Correlation Heatmap", fontweight="bold", pad=20)
    plt.tight_layout(); plt.savefig(os.path.join(FIGURES_DIR, "correlation_heatmap.png"), bbox_inches="tight"); plt.close()

def run_full_eda(df):
    logger.info("Starting EDA...")
    plot_price_distribution(df); plot_airline_vs_price(df); plot_stops_analysis(df)
    logger.info("EDA complete")
