import os
import json
import numpy as np
import pandas as pd

from config import get_augmentation_configs, METRICS


def create_comparison_table(results, dataset_name, ratio):
    methods = ['Baseline', 'SMOTE', 'ADASYN', 'CTGAN']
    classifiers = ['LogisticRegression', 'RandomForest', 'XGBoost']

    columns = []
    for variation in ['V1_Default', 'V2_Tuned']:
        for metric in METRICS:
            columns.append((variation, metric))

    multi_index = pd.MultiIndex.from_tuples(columns, names=['Variation', 'Metric'])

    row_index = []
    for method in methods:
        for clf in classifiers:
            row_index.append((method, clf))

    multi_row_index = pd.MultiIndex.from_tuples(row_index, names=['Method', 'Classifier'])

    comparison_df = pd.DataFrame(index=multi_row_index, columns=multi_index)

    for variation in ['V1_Default', 'V2_Tuned']:
        for method in methods:
            for clf in classifiers:
                for metric in METRICS:
                    try:
                        value = results[variation][method][clf][metric]
                        comparison_df.loc[(method, clf), (variation, metric)] = value
                    except KeyError:
                        comparison_df.loc[(method, clf), (variation, metric)] = np.nan

    return comparison_df


def save_results_to_excel(all_results, dataset_prefix, display_name):
    os.makedirs('results', exist_ok=True)

    filename = f"results/{dataset_prefix}_results.xlsx"
    with pd.ExcelWriter(filename, engine='openpyxl') as writer:
        for ratio_name, ratio_data in all_results.items():
            ratio_num = ratio_name.split('_')[1]
            results = ratio_data['results']
            comparison_table = create_comparison_table(results, display_name, int(ratio_num))
            comparison_table.to_excel(writer, sheet_name=f"Ratio_1_{ratio_num}")

    print(f"Saved: {filename}")


def save_experiment_config(dataset_name, target_col):
    config = {
        'dataset': dataset_name,
        'target_column': target_col,
        'imbalance_ratios': [10, 100, 1000],
        'classifiers': {
            'LogisticRegression': {'max_iter': 1000, 'random_state': 42},
            'RandomForest': {'n_estimators': 100, 'random_state': 42},
            'XGBoost': {'n_estimators': 100, 'eval_metric': 'logloss',
                        'random_state': 42, 'use_label_encoder': False}
        },
        'augmentation_configs': get_augmentation_configs(),
        'train_test_split': {'test_size': 0.2, 'stratify': True, 'random_state': 42},
        'metrics': METRICS,
        'pos_label': 1
    }

    os.makedirs('results', exist_ok=True)
    filepath = f'results/{dataset_name}_config.json'
    with open(filepath, 'w') as f:
        json.dump(config, f, indent=2)

    print(f"Saved: {filepath}")
