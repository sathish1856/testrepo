import numpy as np
from collections import defaultdict
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

from config import get_classifiers, get_augmentation_configs, RANDOM_STATE, TEST_SIZE
from utils.augmentation import apply_augmentation


def evaluate_model(clf, X_test, y_test):
    try:
        y_pred = clf.predict(X_test)
        y_pred_proba = clf.predict_proba(X_test)[:, 1]

        class_counts = np.bincount(y_test)
        minority_class = np.argmin(class_counts)
        if minority_class != 1:
            print(f"Warning: Expected minority class to be 1, but found {minority_class}")

        metrics = {
            'F1': round(f1_score(y_test, y_pred, pos_label=1), 4),
            'Precision': round(precision_score(y_test, y_pred, pos_label=1), 4),
            'Recall': round(recall_score(y_test, y_pred, pos_label=1), 4),
            'AUC-ROC': round(roc_auc_score(y_test, y_pred_proba), 4)
        }
        return metrics, y_pred, y_pred_proba
    except Exception as e:
        print(f"Error in evaluation: {str(e)}")
        return {'F1': np.nan, 'Precision': np.nan, 'Recall': np.nan, 'AUC-ROC': np.nan}, None, None


def run_experiment(df, target_col, dataset_name, ratio):
    print(f"RUNNING EXPERIMENT: {dataset_name} - Ratio 1:{ratio}")

    X = df.drop(target_col, axis=1).values
    y = df[target_col].values

    class_counts = np.bincount(y)
    minority_class = np.argmin(class_counts)
    print(f"Dataset class distribution: {dict(enumerate(class_counts))}")
    print(f"Minority class: {minority_class} ({class_counts[minority_class]} samples)")
    print(f"Majority class: {1 - minority_class} ({class_counts[1 - minority_class]} samples)")

    if minority_class != 1:
        print(f"ERROR: Expected minority class to be 1, but found {minority_class}")
        print("Please check dataset preprocessing")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print(f"Train shape: {X_train_scaled.shape}, Test shape: {X_test_scaled.shape}")
    print(f"Train class distribution: {np.bincount(y_train)}")
    print(f"Test class distribution: {np.bincount(y_test)}")

    results = defaultdict(dict)
    predictions = defaultdict(dict)
    classifiers = get_classifiers()
    augmentation_configs = get_augmentation_configs()

    print("\nRunning Baseline (No Augmentation)")
    baseline_results = {}
    baseline_preds = {}
    for clf_name, clf in classifiers.items():
        print(f"Training {clf_name}...")
        clf.fit(X_train_scaled, y_train)
        metrics, y_pred, y_pred_proba = evaluate_model(clf, X_test_scaled, y_test)
        baseline_results[clf_name] = metrics
        baseline_preds[clf_name] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba}
        print(f"  {clf_name} - F1: {metrics['F1']}, Precision: {metrics['Precision']}, "
              f"Recall: {metrics['Recall']}, AUC: {metrics['AUC-ROC']}")

    results['V1_Default']['Baseline'] = baseline_results.copy()
    results['V2_Tuned']['Baseline'] = baseline_results.copy()
    predictions['V1_Default']['Baseline'] = baseline_preds.copy()
    predictions['V2_Tuned']['Baseline'] = baseline_preds.copy()

    for variation_name, aug_config in augmentation_configs.items():
        print(f"\n--- Running {variation_name} ---")

        for aug_method, aug_params in aug_config.items():
            print(f"\nApplying {aug_method} augmentation...")

            X_train_aug, y_train_aug = apply_augmentation(
                X_train_scaled, y_train, aug_method, aug_params
            )

            print(f"  Augmented training shape: {X_train_aug.shape}")
            print(f"  Augmented class distribution: {np.bincount(y_train_aug)}")

            method_results = {}
            method_preds = {}
            for clf_name, clf in classifiers.items():
                print(f"  Training {clf_name}...")
                try:
                    clf.fit(X_train_aug, y_train_aug)
                    metrics, y_pred, y_pred_proba = evaluate_model(clf, X_test_scaled, y_test)
                    method_results[clf_name] = metrics
                    method_preds[clf_name] = {'y_pred': y_pred, 'y_pred_proba': y_pred_proba}
                    print(f"    {clf_name} - F1: {metrics['F1']}, Precision: {metrics['Precision']}, "
                          f"Recall: {metrics['Recall']}, AUC: {metrics['AUC-ROC']}")
                except Exception as e:
                    print(f"    Error training {clf_name}: {str(e)}")
                    method_results[clf_name] = {'F1': np.nan, 'Precision': np.nan,
                                                'Recall': np.nan, 'AUC-ROC': np.nan}
                    method_preds[clf_name] = {'y_pred': None, 'y_pred_proba': None}

            results[variation_name][aug_method] = method_results
            predictions[variation_name][aug_method] = method_preds

    return results, predictions, y_test
