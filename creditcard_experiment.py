import warnings
import numpy as np
import pandas as pd

from config import IMBALANCE_RATIOS
from utils.data_utils import create_and_save_imbalanced_datasets, preprocess_creditcard
from utils.evaluation import run_experiment
from utils.results_io import create_comparison_table, save_results_to_excel, save_experiment_config
from utils.visualization import plot_pr_curves, plot_f1_delta_chart, plot_metrics_comparison

warnings.filterwarnings('ignore')
np.random.seed(42)

DATASET_PREFIX = 'creditcard'
DISPLAY_NAME = 'Credit Card'
CSV_PATH = 'creditcard.csv'


def main():
    # Load data and auto-detect target column
    fraud_df = pd.read_csv(CSV_PATH)
    print(f"Credit Card shape: {fraud_df.shape}")

    target_col = 'Class' if 'Class' in fraud_df.columns else fraud_df.columns[-1]
    print(f"Target: '{target_col}'")
    print(f"Class distribution:\n{fraud_df[target_col].value_counts()}")

    # Create imbalanced datasets
    create_and_save_imbalanced_datasets(
        fraud_df, target_col, DATASET_PREFIX, DISPLAY_NAME, IMBALANCE_RATIOS
    )

    # Run experiments for each ratio
    all_results = {}
    for ratio in IMBALANCE_RATIOS:
        filename = f"imbalanced_datasets/{DATASET_PREFIX}_1_{ratio}.csv"
        df = pd.read_csv(filename)
        df = preprocess_creditcard(df, target_col)

        results, predictions, y_test = run_experiment(df, target_col, DISPLAY_NAME, ratio)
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
    save_experiment_config(DATASET_PREFIX, target_col)

    # Generate visualizations
    plot_f1_delta_chart(all_results, DISPLAY_NAME)
    plot_metrics_comparison(all_results, DISPLAY_NAME)

    print("\nCredit Card experiment complete.")


if __name__ == '__main__':
    main()
