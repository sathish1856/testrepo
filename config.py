import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
TEST_SIZE = 0.2
IMBALANCE_RATIOS = [10, 100, 1000]
METRICS = ['F1', 'Precision', 'Recall', 'AUC-ROC']


def get_classifiers():
    return {
        'LogisticRegression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        'RandomForest': RandomForestClassifier(n_estimators=100, random_state=RANDOM_STATE),
        'XGBoost': XGBClassifier(n_estimators=100, eval_metric='logloss',
                                 random_state=RANDOM_STATE, use_label_encoder=False)
    }


def get_augmentation_configs():
    return {
        'V1_Default': {
            'SMOTE': {'k_neighbors': 5, 'sampling_strategy': 'auto', 'random_state': RANDOM_STATE},
            'ADASYN': {'n_neighbors': 5, 'sampling_strategy': 'auto', 'random_state': RANDOM_STATE},
            'CTGAN': {'epochs': 100, 'batch_size': 500}
        },
        'V2_Tuned': {
            'SMOTE': {'k_neighbors': 3, 'sampling_strategy': 0.5, 'random_state': RANDOM_STATE},
            'ADASYN': {'n_neighbors': 10, 'sampling_strategy': 0.5, 'random_state': RANDOM_STATE},
            'CTGAN': {'epochs': 150, 'batch_size': 100}
        }
    }
