import os
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import precision_recall_curve, average_precision_score

from config import IMBALANCE_RATIOS


def plot_pr_curves(predictions, y_test, dataset_name, ratio, variation='V1_Default'):
    os.makedirs('results/plots', exist_ok=True)

    methods = [m for m in predictions[variation].keys()]
    classifiers = list(next(iter(predictions[variation].values())).keys())

    fig, axes = plt.subplots(1, len(classifiers), figsize=(6 * len(classifiers), 5))
    if len(classifiers) == 1:
        axes = [axes]

    for idx, clf_name in enumerate(classifiers):
        ax = axes[idx]
        for method in methods:
            preds = predictions[variation][method].get(clf_name)
            if preds is None or preds['y_pred_proba'] is None:
                continue
            y_proba = preds['y_pred_proba']
            precision, recall, _ = precision_recall_curve(y_test, y_proba)
            ap = average_precision_score(y_test, y_proba)
            ax.plot(recall, precision, label=f'{method} (AP={ap:.3f})')

        ax.set_xlabel('Recall')
        ax.set_ylabel('Precision')
        ax.set_title(f'{clf_name}')
        ax.legend(loc='best', fontsize=8)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'PR Curves - {dataset_name} (1:{ratio}, {variation})', fontsize=14)
    plt.tight_layout()
    filepath = f'results/plots/{dataset_name}_pr_curves_1_{ratio}_{variation}.png'
    plt.savefig(filepath, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"Saved: {filepath}")


def plot_f1_delta_chart(all_results, dataset_name):
    os.makedirs('results/plots', exist_ok=True)

    aug_methods = ['SMOTE', 'ADASYN', 'CTGAN']
    classifiers = ['LogisticRegression', 'RandomForest', 'XGBoost']

    for variation in ['V1_Default', 'V2_Tuned']:
        fig, axes = plt.subplots(1, len(classifiers), figsize=(6 * len(classifiers), 5))
        if len(classifiers) == 1:
            axes = [axes]

        for idx, clf_name in enumerate(classifiers):
            ax = axes[idx]
            x_positions = np.arange(len(IMBALANCE_RATIOS))
            width = 0.25

            for i, aug_method in enumerate(aug_methods):
                deltas = []
                for ratio in IMBALANCE_RATIOS:
                    ratio_key = f"1_{ratio}"
                    results = all_results[ratio_key]['results']
                    try:
                        baseline_f1 = results[variation]['Baseline'][clf_name]['F1']
                        aug_f1 = results[variation][aug_method][clf_name]['F1']
                        delta = aug_f1 - baseline_f1
                    except (KeyError, TypeError):
                        delta = 0
                    deltas.append(delta)

                bars = ax.bar(x_positions + i * width, deltas, width, label=aug_method)
                for bar, delta in zip(bars, deltas):
                    va = 'bottom' if delta >= 0 else 'top'
                    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                            f'{delta:+.3f}', ha='center', va=va, fontsize=7)

            ax.set_xlabel('Imbalance Ratio')
            ax.set_ylabel('F1 Delta (Augmented - Baseline)')
            ax.set_title(f'{clf_name}')
            ax.set_xticks(x_positions + width)
            ax.set_xticklabels([f'1:{r}' for r in IMBALANCE_RATIOS])
            ax.legend(fontsize=8)
            ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax.grid(True, alpha=0.3, axis='y')

        fig.suptitle(f'F1 Score Improvement Over Baseline - {dataset_name} ({variation})', fontsize=14)
        plt.tight_layout()
        filepath = f'results/plots/{dataset_name}_f1_delta_{variation}.png'
        plt.savefig(filepath, dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Saved: {filepath}")


def plot_metrics_comparison(all_results, dataset_name):
    os.makedirs('results/plots', exist_ok=True)

    methods = ['Baseline', 'SMOTE', 'ADASYN', 'CTGAN']
    classifiers = ['LogisticRegression', 'RandomForest', 'XGBoost']
    metrics = ['F1', 'Precision', 'Recall', 'AUC-ROC']

    for variation in ['V1_Default', 'V2_Tuned']:
        for ratio in IMBALANCE_RATIOS:
            ratio_key = f"1_{ratio}"
            results = all_results[ratio_key]['results']

            fig, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 5))

            for m_idx, metric in enumerate(metrics):
                ax = axes[m_idx]
                x = np.arange(len(classifiers))
                width = 0.18

                for i, method in enumerate(methods):
                    values = []
                    for clf in classifiers:
                        try:
                            values.append(results[variation][method][clf][metric])
                        except (KeyError, TypeError):
                            values.append(0)
                    ax.bar(x + i * width, values, width, label=method)

                ax.set_xlabel('Classifier')
                ax.set_ylabel(metric)
                ax.set_title(metric)
                ax.set_xticks(x + width * 1.5)
                ax.set_xticklabels(classifiers, rotation=45, ha='right', fontsize=8)
                ax.legend(fontsize=7)
                ax.set_ylim(0, 1.05)
                ax.grid(True, alpha=0.3, axis='y')

            fig.suptitle(f'{dataset_name} - 1:{ratio} ({variation})', fontsize=14)
            plt.tight_layout()
            filepath = f'results/plots/{dataset_name}_metrics_1_{ratio}_{variation}.png'
            plt.savefig(filepath, dpi=150, bbox_inches='tight')
            plt.close()
            print(f"Saved: {filepath}")
