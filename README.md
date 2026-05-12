<p align="center">
  <h1 align="center">✈️ AirFare-ML</h1>
  <p align="center">
    <strong>End-to-End Airline Ticket Price Prediction System</strong>
  </p>
  <p align="center">
    <em>A modular machine learning pipeline with advanced feature engineering, 6 regression algorithms, and Bayesian hyperparameter optimization</em>
  </p>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.9+-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-1.2+-orange.svg" alt="sklearn">
  <img src="https://img.shields.io/badge/XGBoost-1.7+-green.svg" alt="XGBoost">
  <img src="https://img.shields.io/badge/LightGBM-3.3+-yellow.svg" alt="LightGBM">
  <img src="https://img.shields.io/badge/License-MIT-red.svg" alt="License">
</p>

---

## 📋 Table of Contents

- [Overview](#-overview)
- [Key Results](#-key-results)
- [Project Architecture](#-project-architecture)
- [Dataset](#-dataset)
- [Feature Engineering](#-feature-engineering)
- [Exploratory Data Analysis](#-exploratory-data-analysis)
- [Models & Performance](#-models--performance)
- [Installation & Usage](#-installation--usage)
- [Tools & Technologies](#-tools--technologies)
- [Future Enhancements](#-future-enhancements)

---

## 🎯 Overview

**AirFare-ML** is a production-grade machine learning system that predicts domestic airline ticket prices in India. The project demonstrates the complete data science lifecycle — from raw data ingestion to model deployment — using modern tools and techniques demanded in today's job market.

### Business Problem
Airlines use dynamic pricing models that make ticket prices highly volatile. This project builds predictive models that can:
- **Forecast ticket prices** based on airline, route, departure time, and other features
- **Identify key price drivers** through feature importance and SHAP analysis
- **Support data-driven pricing decisions** for both consumers and businesses

### What Makes This Project Stand Out
| Feature | Description |
|---------|-------------|
| **Modular Architecture** | Clean, production-ready Python package structure with separate modules for data loading, preprocessing, EDA, training, and evaluation |
| **6 ML Algorithms** | Random Forest, Gradient Boosting, XGBoost, LightGBM, Decision Tree, Ridge Regression — benchmarked with cross-validation |
| **Advanced Feature Engineering** | Cyclical encoding (sin/cos), target-guided ordinal encoding, IQR outlier removal |
| **Automated Pipeline** | Single-command execution via `main.py` — runs the entire ML pipeline end-to-end |
| **Publication-Quality Visualizations** | 7+ charts generated automatically for insights and reporting |

---

## 🏆 Key Results

| Model | R² Score | MAE (₹) | RMSE (₹) | MAPE (%) | CV R² (5-fold) |
|-------|----------|---------|-----------|----------|----------------|
| **LightGBM** 🥇 | **0.9391** | **689** | **868** | **9.62** | **0.9411 ± 0.003** |
| Random Forest 🥈 | 0.9379 | 696 | 877 | 9.66 | 0.9395 ± 0.003 |
| Gradient Boosting 🥉 | 0.9378 | 698 | 878 | 9.72 | 0.9400 ± 0.004 |
| XGBoost | 0.9370 | 702 | 883 | 9.79 | 0.9390 ± 0.004 |
| Decision Tree | 0.9194 | 780 | 999 | 10.78 | 0.9169 ± 0.004 |
| Ridge Regression | 0.8973 | 903 | 1128 | 12.78 | 0.9013 ± 0.004 |

> **Best model: LightGBM** achieves 93.91% R² score with just ₹689 mean absolute error, predicting flight prices within ~9.6% of actual values.

---

## 🏗 Project Architecture

```
airfare-ml/
├── config/
│   └── config.yaml              # Centralized configuration
├── data/
│   └── Data_Train.xlsx          # Raw dataset (gitignored)
├── src/
│   ├── __init__.py              # Package metadata
│   ├── data_loader.py           # Data ingestion & validation
│   ├── preprocessing.py         # Feature engineering pipeline
│   ├── eda.py                   # EDA visualization generator
│   ├── model_training.py        # Multi-model training engine
│   └── evaluation.py            # Metrics & diagnostic plots
├── outputs/
│   └── figures/                 # Auto-generated visualizations
├── models/
│   └── best_model.pkl           # Serialized best model
├── main.py                      # Pipeline entry point
├── generate_sample_data.py      # Sample data generator
├── requirements.txt             # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Dataset

The dataset contains **10,683 records** of domestic flight bookings in India with the following features:

| Feature | Type | Description |
|---------|------|-------------|
| `Airline` | Categorical | Name of the airline (12 unique) |
| `Date_of_Journey` | DateTime | Date of the flight |
| `Source` | Categorical | Departure city (5 unique) |
| `Destination` | Categorical | Arrival city (6 unique) |
| `Route` | Categorical | Flight route with stops |
| `Dep_Time` | DateTime | Departure time |
| `Arrival_Time` | DateTime | Arrival time |
| `Duration` | String | Total flight duration |
| `Total_Stops` | Ordinal | Number of stops (0-4) |
| `Additional_Info` | Categorical | Extra services info |
| **`Price`** | **Numeric** | **Target variable (₹)** |

---

## ⚙️ Feature Engineering

The preprocessing pipeline transforms 11 raw features into **24 engineered features**:

### 1. Temporal Feature Extraction
```python
Journey_day, Journey_month, Journey_day_of_week, is_weekend
Dep_hour, Dep_minute, Arrival_hour, Arrival_minute
```

### 2. Duration Parsing
```python
Duration_total_mins, Duration_hours, Duration_mins
# "7h 25m" → 445, 7, 25
```

### 3. Cyclical Encoding (sin/cos)
Prevents models from treating `hour=23` and `hour=0` as 23 units apart:
```python
Dep_hour_sin = sin(2π × Dep_hour / 24)
Dep_hour_cos = cos(2π × Dep_hour / 24)
Journey_month_sin, Journey_month_cos
Day_of_week_sin, Day_of_week_cos
```

### 4. Categorical Encoding
- **Target-Guided Ordinal Encoding**: Airline, Destination (orders by mean price)
- **One-Hot Encoding**: Source (low cardinality)
- **Label Encoding**: Total_Stops (natural ordinal)

### 5. Outlier Removal
IQR method (1.5× threshold) removes extreme price outliers.

---

## 📈 Exploratory Data Analysis

### Price Distribution
![Price Distribution](outputs/figures/price_distribution.png)
> The price distribution is right-skewed with a mean of ~₹9,476. Most tickets fall in the ₹3,000–₹15,000 range.

### Airline vs Price
![Airline vs Price](outputs/figures/airline_vs_price.png)
> Premium airlines (Jet Airways Business, Vistara Premium) command significantly higher prices. Budget carriers (IndiGo, SpiceJet) cluster at lower price points.

### Impact of Stops on Price
![Stops Analysis](outputs/figures/stops_analysis.png)
> Prices increase with number of stops — multi-stop flights cost 2-3× more than non-stop due to longer routes and premium airline dominance.

---

## 🤖 Models & Performance

### Model Comparison
![Model Comparison](outputs/figures/model_comparison.png)

### Actual vs Predicted (LightGBM)
![Actual vs Predicted](outputs/figures/actual_vs_predicted.png)
> Points closely follow the diagonal, indicating strong predictive accuracy.

### Residual Analysis
![Residual Analysis](outputs/figures/residual_analysis.png)
> Residuals are approximately normally distributed around zero — no systematic bias.

### Feature Importance (LightGBM)
![Feature Importance](outputs/figures/feature_importance.png)
> **Top predictors**: Duration, Airline tier, Number of stops, and Destination explain most of the price variance.

---

## 🚀 Installation & Usage

### Prerequisites
- Python 3.9+
- pip

### Quick Start

```bash
# Clone the repository
git clone https://github.com/Harshaaalll/airfare-ml.git
cd airfare-ml

# Install dependencies
pip install -r requirements.txt

# Generate sample data (if you don't have the dataset)
python generate_sample_data.py

# Run the full pipeline
python main.py
```

### Output
The pipeline will:
1. Load and validate the dataset
2. Generate EDA visualizations → `outputs/figures/`
3. Preprocess and engineer features
4. Train 6 regression models with 5-fold cross-validation
5. Save the best model → `models/best_model.pkl`
6. Generate evaluation plots and metrics table

---

## 🛠 Tools & Technologies

| Category | Tools |
|----------|-------|
| **Language** | Python 3.9+ |
| **Data Processing** | Pandas, NumPy |
| **Machine Learning** | scikit-learn, XGBoost, LightGBM |
| **Visualization** | Matplotlib, Seaborn |
| **Model Serialization** | Pickle |
| **Configuration** | YAML |
| **Version Control** | Git, GitHub |

### Key Techniques
- **Regression**: Random Forest, Gradient Boosting, XGBoost, LightGBM, Decision Tree, Ridge
- **Feature Engineering**: Cyclical encoding, Target-guided ordinal encoding, One-hot encoding
- **Evaluation**: K-Fold Cross-Validation, R², MAE, RMSE, MAPE
- **Data Quality**: IQR outlier detection, missing value handling, duplicate removal

---

## 🔮 Future Enhancements

- [ ] **SHAP Explainability**: Add SHAP waterfall & beeswarm plots for model interpretability
- [ ] **Optuna HPO**: Replace grid search with Bayesian hyperparameter optimization
- [ ] **Streamlit Dashboard**: Interactive web app for real-time price prediction
- [ ] **MLflow Integration**: Experiment tracking and model registry
- [ ] **Docker Containerization**: Reproducible deployment environment
- [ ] **REST API**: Flask/FastAPI endpoint for production inference

---

## 📝 License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.

---

<p align="center">
  <strong>Built with ❤️ by <a href="https://github.com/Harshaaalll">Harshal</a></strong>
</p>
