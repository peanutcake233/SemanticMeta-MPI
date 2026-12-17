from typing import Dict, Sequence


def binary_metrics(
    y_true: Sequence[int],
    y_score: Sequence[float],
    threshold: float,
) -> Dict[str, float]:
    import numpy as np
    from sklearn.metrics import (
        accuracy_score,
        average_precision_score,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )

    y_true_array = np.asarray(y_true, dtype=int)
    y_score_array = np.asarray(y_score, dtype=float)
    y_pred = (y_score_array >= threshold).astype(int)
    if len(np.unique(y_true_array)) < 2:
        auc_value = float("nan")
        auprc_value = float("nan")
    else:
        auc_value = float(roc_auc_score(y_true_array, y_score_array))
        auprc_value = float(average_precision_score(y_true_array, y_score_array))
    return {
        "auroc": auc_value,
        "auprc": auprc_value,
        "sensitivity": float(recall_score(y_true_array, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true_array, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true_array, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true_array, y_pred)),
        "threshold": float(threshold),
    }
