"""LOOCV logistic regression pipeline for predicting B-cell aplasia outcome from cell type proportions."""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.utils import resample


def run_loocv(proportions: pd.DataFrame, metadata: pd.DataFrame, task: str = "BCAL_vs_rest"):
    """
    Run LOOCV using logistic regression on cell type proportions.

    Args:
        proportions: DataFrame (n_patients x n_cell_types), index = patient_id
        metadata: DataFrame with columns [patient_id, BCA_group]
        task: 'BCAL_vs_rest' or 'BCA1_vs_rest'

    Returns:
        dict with keys: auc, ci_lower, ci_upper, fpr, tpr, y_true, y_score, per_patient_df
    """
    meta = metadata.set_index("patient_id")
    X = proportions.loc[proportions.index.isin(meta.index)]
    y_labels = meta.loc[X.index, "BCA_group"]

    if task == "BCAL_vs_rest":
        y = (y_labels == "BCA-L").astype(int)
    elif task == "BCA1_vs_rest":
        y = (y_labels == "BCA-1").astype(int)
    else:
        raise ValueError(f"Unknown task: {task}")

    X_arr = X.values
    y_arr = y.values
    patient_ids = X.index.tolist()

    y_scores = np.zeros(len(y_arr))
    y_preds = np.zeros(len(y_arr), dtype=int)

    scaler = StandardScaler()

    for i in range(len(y_arr)):
        X_train = np.delete(X_arr, i, axis=0)
        y_train = np.delete(y_arr, i)
        X_test = X_arr[i : i + 1]

        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)

        clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
        clf.fit(X_train_scaled, y_train)

        y_scores[i] = clf.predict_proba(X_test_scaled)[0, 1]
        y_preds[i] = clf.predict(X_test_scaled)[0]

    auc = roc_auc_score(y_arr, y_scores)
    fpr, tpr, _ = roc_curve(y_arr, y_scores)

    rng = np.random.RandomState(42)
    boot_aucs = []
    for _ in range(1000):
        idx = resample(range(len(y_arr)), random_state=rng)
        if len(np.unique(y_arr[idx])) < 2:
            continue
        boot_aucs.append(roc_auc_score(y_arr[idx], y_scores[idx]))
    ci_lower = np.percentile(boot_aucs, 2.5)
    ci_upper = np.percentile(boot_aucs, 97.5)

    label_name = "BCA-L" if task == "BCAL_vs_rest" else "BCA-1"
    per_patient_df = pd.DataFrame({
        "Patient ID": patient_ids,
        "BCA Group": y_labels.values,
        f"True ({label_name})": ["Positive" if v == 1 else "Negative" for v in y_arr],
        f"Predicted ({label_name})": ["Positive" if v == 1 else "Negative" for v in y_preds],
        "Score": np.round(y_scores, 3),
    })

    return {
        "auc": auc,
        "ci_lower": ci_lower,
        "ci_upper": ci_upper,
        "fpr": fpr,
        "tpr": tpr,
        "y_true": y_arr,
        "y_score": y_scores,
        "per_patient_df": per_patient_df,
    }


def get_per_patient_scores(proportions: pd.DataFrame, metadata: pd.DataFrame, task: str = "BCAL_vs_rest") -> pd.DataFrame:
    """Run LOOCV and return per-patient predicted probabilities indexed by Patient ID."""
    result = run_loocv(proportions, metadata, task=task)
    return result["per_patient_df"].set_index("Patient ID")
