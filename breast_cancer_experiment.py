import warnings
import numpy as np
import pandas as pd

from config import IMBALANCE_RATIOS
from utils.data_utils import create_and_save_imbalanced_datasets, preprocess_breast_cancer
from utils.evaluation import run_experiment
from utils.results_io import create_comparison_table, save_results_to_excel, save_experiment_config
from utils.visualization import plot_pr_curves, plot_f1_delta_chart, plot_metrics_comparison

warnings.filterwarnings('ignore')
np.random.seed(42)

DATASET_PREFIX = 'breast_cancer'
TARGET_COL = 'Status'
DISPLAY_NAME = 'Breast Cancer'
CSV_PATH = 'Breast_Cancer.csv'


def main():
    # Load data
    cancer_df = pd.read_csv(CSV_PATH)
    print(f"Breast Cancer shape: {cancer_df.shape}")
    print(f"Target: '{TARGET_COL}'")
    print(f"Class distribution:\n{cancer_df[TARGET_COL].value_counts()}")

    # Create imbalanced datasets
    create_and_save_imbalanced_datasets(
        cancer_df, TARGET_COL, DATASET_PREFIX, DISPLAY_NAME, IMBALANCE_RATIOS
    )

    # Run experiments for each ratio
    all_results = {}
    for ratio in IMBALANCE_RATIOS:
        filename = f"imbalanced_datasets/{DATASET_PREFIX}_1_{ratio}.csv"
        df = pd.read_csv(filename)
        df = preprocess_breast_cancer(df, TARGET_COL)

        results, predictions, y_test = run_experiment(df, TARGET_COL, DISPLAY_NAME, ratio)
        all_results[f"1_{ratio}"] = {
            'results': results,
            'predictions': predictions,
            'y_test': y_test
        }

        # Print comparison table
        comparison_table = create_comparison_table(results, DISPLAY_NAME, ratio)
        print(f"\nCOMPARISON TABLE: {DISPLAY_NAME} - Ratio 1:{ratio}")
        print(comparison_table.to_string())

        # PR curves for each ratio
        for variation in ['V1_Default', 'V2_Tuned']:
            plot_pr_curves(predictions, y_test, DATASET_PREFIX, ratio, variation)

    # Save results
    save_results_to_excel(all_results, DATASET_PREFIX, DISPLAY_NAME)
    save_experiment_config(DATASET_PREFIX, TARGET_COL)

    # Generate visualizations
    plot_f1_delta_chart(all_results, DISPLAY_NAME)
    plot_metrics_comparison(all_results, DISPLAY_NAME)

    print("\nBreast Cancer experiment complete.")


if __name__ == '__main__':
    main()
