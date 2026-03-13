import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE, ADASYN
from ctgan import CTGAN


def apply_augmentation(X_train, y_train, method, params):
    if method == 'SMOTE':
        smote = SMOTE(**params)
        X_res, y_res = smote.fit_resample(X_train, y_train)
    elif method == 'ADASYN':
        adasyn = ADASYN(**params)
        X_res, y_res = adasyn.fit_resample(X_train, y_train)
    elif method == 'CTGAN':
        feature_cols = [f'feature_{i}' for i in range(X_train.shape[1])]
        X_train_df = pd.DataFrame(X_train, columns=feature_cols)
        y_train_df = pd.DataFrame(y_train, columns=['target'])
        data_for_ctgan = pd.concat([X_train_df, y_train_df], axis=1)
        discrete_columns = ['target']

        ctgan_model = CTGAN(epochs=params['epochs'], batch_size=params['batch_size'])
        ctgan_model.fit(data_for_ctgan, discrete_columns=discrete_columns)

        minority_class = y_train_df['target'].value_counts().idxmin()
        majority_class_count = y_train_df['target'].value_counts().max()
        minority_class_count = y_train_df['target'].value_counts().min()

        num_samples_to_generate = majority_class_count - minority_class_count

        synthetic_data = ctgan_model.sample(num_samples_to_generate)

        synthetic_minority_samples = synthetic_data[synthetic_data['target'] == minority_class]

        if len(synthetic_minority_samples) < num_samples_to_generate:
            remaining_needed = num_samples_to_generate - len(synthetic_minority_samples)
            synthetic_minority_samples = pd.concat([
                synthetic_minority_samples,
                synthetic_data[synthetic_data['target'] != minority_class].sample(
                    n=remaining_needed, replace=True, random_state=42
                )
            ]).reset_index(drop=True)

        X_res_df = pd.concat([X_train_df, synthetic_minority_samples.drop(columns=['target'])], ignore_index=True)
        y_res_df = pd.concat([y_train_df, synthetic_minority_samples[['target']]], ignore_index=True)

        X_res = X_res_df.values
        y_res = y_res_df['target'].values
    else:
        raise ValueError(f"Unknown augmentation method: {method}")

    return X_res, y_res
