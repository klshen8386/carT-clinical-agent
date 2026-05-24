"""Utilities for loading per-cell scGPT-FT predictions and computing per-patient cell type proportions."""

import pandas as pd
import numpy as np

CELL_TYPES = [
    "CD4+Activated-FOS/JUN+", "CD4+Basal-FOS/JUN+", "CD4+Cytotoxic",
    "CD4+Immune-signaling", "CD4+Memory", "CD4+Th1", "CD4+Th2/Th9/Th17",
    "CD4+Treg", "CD8+Cytotoxic", "CD8+Naive", "CD8+XCL1/2+",
    "MHC II+", "Proliferative_G2M", "Proliferative_G2M/S",
    "Proliferative_S", "Tc1/Tc2", "Th1/Tc1"
]

BCA_LABEL_MAP = {"BCA1": "BCA-1", "BCA2": "BCA-2", "BCA3": "BCA-2", "BCA-L": "BCA-L"}


def compute_proportions(df: pd.DataFrame, pred_col: str = "scGPT_FT_pred") -> pd.DataFrame:
    """
    Given a per-cell prediction DataFrame, compute per-patient cell type proportions.

    Args:
        df: DataFrame with columns [patient_id, BCA_group, pred_col]
        pred_col: name of the prediction column (default: 'scGPT_FT_pred')

    Returns:
        DataFrame with shape (n_patients, n_cell_types), index = patient_id
    """
    proportions = (
        df.groupby(["patient_id", pred_col])
        .size()
        .unstack(fill_value=0)
    )
    proportions = proportions.div(proportions.sum(axis=1), axis=0)
    for ct in CELL_TYPES:
        if ct not in proportions.columns:
            proportions[ct] = 0.0
    return proportions[CELL_TYPES]


def load_all_predictions(data_dir: str, model: str, condition: str) -> pd.DataFrame:
    """
    Load and concatenate prediction CSVs for all BCA groups for a given model/condition.
    Normalizes 'BCA group' column (space, not underscore) and maps BCA3 -> BCA-2.

    Args:
        data_dir: path to data/predictions/
        model: 'scGPT_FT'
        condition: 'CD19' or 'Basal'

    Returns:
        Concatenated DataFrame with all patients, normalized BCA_group column added.
    """
    dfs = []
    for bca in ["BCA1", "BCA2", "BCAL"]:
        path = f"{data_dir}/{model}_{bca}_{condition}.csv"
        df = pd.read_csv(path)
        dfs.append(df)
    combined = pd.concat(dfs, ignore_index=True)
    combined["BCA_group"] = combined["BCA group"].map(
        lambda x: BCA_LABEL_MAP.get(str(x).strip(), x)
    )
    return combined
