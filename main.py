"""
main.py — Entry point for the AirFare-ML pipeline.
Orchestrates data loading, EDA, preprocessing, training, and evaluation.
"""

import os, sys, logging, warnings
warnings.filterwarnings("ignore")

# Configure logging
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger(__name__)

from src.data_loader import load_dataset, validate_dataset
from src.preprocessing import preprocess_pipeline
from src.eda import run_full_eda
from src.model_training import split_data, train_all_models, save_best_model
from src.evaluation import (plot_model_comparison, plot_actual_vs_predicted,
                            plot_residuals, plot_feature_importance, generate_results_table)


def main():
    logger.info("=" * 60)
    logger.info("AirFare-ML: Airline Ticket Price Prediction Pipeline")
    logger.info("=" * 60)

    # --- Step 1: Load Data ---
    DATA_PATH = "data/Data_Train.xlsx"
    if not os.path.exists(DATA_PATH):
        logger.error(f"Dataset not found at {DATA_PATH}")
        logger.info("Please place Data_Train.xlsx in the data/ directory")
        sys.exit(1)

    raw_df = load_dataset(DATA_PATH)
    raw_df = validate_dataset(raw_df)

    # --- Step 2: EDA (on raw data) ---
    logger.info("\n--- Running Exploratory Data Analysis ---")
    run_full_eda(raw_df)

    # --- Step 3: Preprocess ---
    logger.info("\n--- Preprocessing Data ---")
    processed_df = preprocess_pipeline(raw_df)
    logger.info(f"Final feature set: {list(processed_df.columns)}")

    # --- Step 4: Train Models ---
    logger.info("\n--- Training Models ---")
    X_train, X_test, y_train, y_test = split_data(processed_df)
    results, trained_models = train_all_models(X_train, X_test, y_train, y_test)

    # --- Step 5: Evaluate & Visualize ---
    logger.info("\n--- Generating Evaluation Reports ---")
    plot_model_comparison(results)

    best_name, best_model = save_best_model(trained_models, results)
    y_pred = best_model.predict(X_test)

    plot_actual_vs_predicted(y_test, y_pred, best_name)
    plot_residuals(y_test, y_pred, best_name)
    plot_feature_importance(best_model, list(X_train.columns), best_name)

    results_df = generate_results_table(results)

    # --- Summary ---
    logger.info("\n" + "=" * 60)
    logger.info("RESULTS SUMMARY")
    logger.info("=" * 60)
    print(results_df.to_string())
    logger.info(f"\nBest Model: {best_name} (R² = {results[best_name]['R2']})")
    logger.info("All figures saved to outputs/figures/")
    logger.info("Best model saved to models/best_model.pkl")


if __name__ == "__main__":
    main()
