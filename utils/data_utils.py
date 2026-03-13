import os
import numpy as np
import pandas as pd

from config import RANDOM_STATE


def create_imbalanced_dataset(df, target_col, ratio, dataset_name):
    minority_class = df[target_col].value_counts().idxmin()
    majority_class = df[target_col].value_counts().idxmax()

    minority_samples = df[df[target_col] == minority_class]
    majority_samples = df[df[target_col] == majority_class]

    n_minority = len(minority_samples)
    n_majority_target = n_minority * ratio

    print(f"\nCreating {dataset_name} with 1:{ratio} ratio")
    print(f"Minority class ({minority_class}): {n_minority} samples")
    print(f"Target majority samples: {n_majority_target}")

    if len(majority_samples) >= n_majority_target:
        majority_selected = majority_samples.sample(n=n_majority_target, random_state=RANDOM_STATE)
        print(f"Subsampled majority class to {len(majority_selected)} samples")
    else:
        n_repeats = int(np.ceil(n_majority_target / len(majority_samples)))
        majority_repeated = pd.concat([majority_samples] * n_repeats, ignore_index=True)
        majority_selected = majority_repeated.sample(n=n_majority_target, random_state=RANDOM_STATE)
        print(f"Bootstrapped majority class to {len(majority_selected)} samples (repeated {n_repeats} times)")

    imbalanced_df = pd.concat([minority_samples, majority_selected], ignore_index=True)
    imbalanced_df = imbalanced_df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    print(f"Final dataset shape: {imbalanced_df.shape}")
    print(f"Final class distribution: {imbalanced_df[target_col].value_counts().to_dict()}")

    return imbalanced_df


def create_and_save_imbalanced_datasets(df, target_col, dataset_prefix, display_name, ratios):
    os.makedirs('imbalanced_datasets', exist_ok=True)

    print(f"Creating {display_name} imbalanced datasets")
    print("=" * 50)

    for ratio in ratios:
        imbalanced = create_imbalanced_dataset(df, target_col, ratio, f"{display_name} 1:{ratio}")
        filename = f"imbalanced_datasets/{dataset_prefix}_1_{ratio}.csv"
        imbalanced.to_csv(filename, index=False)
        print(f"Saved: {filename}")


def preprocess_breast_cancer(df, target_col='Status'):
    df = df.copy()
    df[target_col] = df[target_col].map({'Alive': 0, 'Dead': 1}).astype(int)
    categorical_cols = df.select_dtypes(include='object').columns.tolist()
    if target_col in categorical_cols:
        categorical_cols.remove(target_col)
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)
    return df


def preprocess_creditcard(df, target_col='Class'):
    df = df.copy()
    df[target_col] = df[target_col].astype(int)
    return df
