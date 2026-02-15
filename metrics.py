from typing import List, Dict, Optional

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    confusion_matrix,
)


def compute_metrics(
    y_true: List[int],
    y_pred: List[int],
    y_prob: Optional[List[List[float]]] = None,
) -> Dict[str, float]:
    """Compute classification metrics.

    Args:
        y_true: Ground truth labels.
        y_pred: Predicted labels.
        y_prob: Predicted class probabilities [N, num_classes].
                Required for AUC-ROC.

    Returns:
        Dict with: accuracy, f1_macro, f1_weighted, precision, recall,
                   auc_roc, tp, fp, tn, fn, fpr, fnr.
    """
    y_true = np.array(y_true)
    y_pred = np.array(y_pred)

    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average="macro", zero_division=0)
    f1_weighted = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    precision = precision_score(y_true, y_pred, average="macro", zero_division=0)
    recall = recall_score(y_true, y_pred, average="macro", zero_division=0)

    # AUC-ROC (requires probability scores)
    auc = 0.0
    if y_prob is not None and len(np.unique(y_true)) > 1:
        y_prob_arr = np.array(y_prob)
        if y_prob_arr.shape[1] == 2:
            # Binary: use probability of positive class
            auc = roc_auc_score(y_true, y_prob_arr[:, 1])
        else:
            auc = roc_auc_score(
                y_true, y_prob_arr, multi_class="ovr", average="macro"
            )

    # Confusion matrix for binary case
    tp, fp, tn, fn, fpr, fnr = 0, 0, 0, 0, 0.0, 0.0
    if len(np.unique(y_true)) == 2:
        cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
        tn, fp, fn, tp = cm.ravel()
        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0.0
        fnr = fn / (fn + tp) if (fn + tp) > 0 else 0.0

    return {
        "accuracy": float(acc),
        "f1_macro": float(f1_macro),
        "f1_weighted": float(f1_weighted),
        "precision": float(precision),
        "recall": float(recall),
        "auc_roc": float(auc),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "fpr": float(fpr),
        "fnr": float(fnr),
    }


def compute_reduction_stats(
    original_graphs,
    reduced_graphs=None,
    num_train_graphs: int = 0,
) -> Dict[str, float]:
    """Compute graph reduction statistics.

    Args:
        original_graphs: List of original training Data objects.
        reduced_graphs: List of reduced / selected / condensed Data objects.
        num_train_graphs: Number of training graphs actually used.

    Returns:
        Dict with avg_nodes_original, avg_nodes_reduced, compression_ratio,
        dataset_compression_ratio, total_nodes_original, total_nodes_reduced,
        num_training_graphs, num_original_graphs.
    """
    num_original = len(original_graphs) if original_graphs else 0
    total_nodes_orig = 0
    avg_orig = 0.0
    if original_graphs:
        total_nodes_orig = sum(g.x.shape[0] for g in original_graphs)
        avg_orig = total_nodes_orig / num_original

    # Per-graph node compression (sparsification metric)
    avg_reduced = avg_orig
    compression = 0.0
    total_nodes_reduced = total_nodes_orig
    if reduced_graphs:
        total_nodes_reduced = sum(g.x.shape[0] for g in reduced_graphs)
        avg_reduced = total_nodes_reduced / len(reduced_graphs)
        if avg_orig > 0:
            compression = 1.0 - avg_reduced / avg_orig

    dataset_compression = (
        1.0 - num_train_graphs / num_original if num_original > 0 else 0.0
    )

    return {
        "avg_nodes_original": float(avg_orig),
        "avg_nodes_reduced": float(avg_reduced),
        "compression_ratio": float(compression),
        "dataset_compression_ratio": float(dataset_compression),
        "total_nodes_original": int(total_nodes_orig),
        "total_nodes_reduced": int(total_nodes_reduced),
        "num_training_graphs": num_train_graphs,
        "num_original_graphs": num_original,
    }


def aggregate_seed_results(
    results_per_seed: List[Dict[str, float]],
) -> Dict[str, str]:
    """Aggregate metrics across seeds into 'mean +/- std' format.

    Args:
        results_per_seed: List of metric dicts from different random seeds.

    Returns:
        Dict mapping metric name → 'mean ± std' string.
    """
    if not results_per_seed:
        return {}

    keys = results_per_seed[0].keys()
    aggregated = {}

    for key in keys:
        values = [r[key] for r in results_per_seed if key in r]
        if not values:
            continue
        # Only aggregate numeric values
        if isinstance(values[0], (int, float)):
            mean = np.mean(values)
            std = np.std(values)
            aggregated[key] = f"{mean:.4f} ± {std:.4f}"
            aggregated[f"{key}_mean"] = float(mean)
            aggregated[f"{key}_std"] = float(std)

    return aggregated
