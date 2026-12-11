"""
evaluation.py - metrics computed from REAL predictions on held-out data.

Terminology (Attack = positive class):
    TP  attack correctly flagged          FP  normal wrongly flagged (false alarm)
    TN  normal correctly passed           FN  attack missed
    Detection rate (= recall = TPR) = TP / (TP + FN)
    False positive rate (FPR)       = FP / (FP + TN)   -> false alarms among normal traffic
    False negative rate (FNR)       = FN / (FN + TP)   -> attacks that slipped through
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score,
    recall_score, roc_auc_score, roc_curve,
)


def _safe_div(a: float, b: float) -> float:
    return float(a / b) if b else 0.0


def compute_metrics(y_true, y_pred, y_score=None) -> dict:
    """All metrics for one detector. y_score (probability) is optional, for ROC-AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    if len(y_true) != len(y_pred):
        raise ValueError("y_true and y_pred must have the same length.")
    # labels=[0,1] keeps the 2x2 shape even if one class is missing
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "detection_rate": _safe_div(tp, tp + fn),
        "false_positive_rate": _safe_div(fp, fp + tn),
        "false_negative_rate": _safe_div(fn, fn + tp),
        "roc_auc": None,
        "confusion_matrix": [[int(tn), int(fp)], [int(fn), int(tp)]],
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "n_records": int(len(y_true)),
    }
    # ROC-AUC needs both classes present AND a score (rules give only yes/no -> None)
    if y_score is not None and len(np.unique(y_true)) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
    return metrics


def roc_points(y_true, y_score) -> dict:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    # keep the file small: at most ~300 points
    if len(fpr) > 300:
        idx = np.linspace(0, len(fpr) - 1, 300).astype(int)
        fpr, tpr = fpr[idx], tpr[idx]
    return {"fpr": fpr.tolist(), "tpr": tpr.tolist()}


def category_detection(categories, y_pred) -> dict:
    """Detection rate per attack category (how many DoS/Probe/R2L/U2R were flagged)."""
    frame = pd.DataFrame({"cat": list(categories), "pred": np.asarray(y_pred).astype(int)})
    out = {}
    for cat, grp in frame.groupby("cat"):
        if cat == "Normal":
            continue
        out[cat] = {"total": int(len(grp)), "detected": int(grp["pred"].sum()),
                    "rate": float(grp["pred"].mean())}
    return out


def time_it(fn, repeats: int = 3) -> tuple[float, object]:
    """Run fn() several times; return (median seconds, last result)."""
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn()
        times.append(time.perf_counter() - start)
    return float(np.median(times)), result


def metrics_table(results: dict) -> pd.DataFrame:
    """{'Model': metrics_dict} -> tidy DataFrame for charts/tables."""
    rows = []
    for name, m in results.items():
        rows.append({
            "Model": name, "Accuracy": m["accuracy"], "Precision": m["precision"],
            "Recall": m["recall"], "F1-score": m["f1"],
            "Detection rate": m["detection_rate"],
            "False positive rate": m["false_positive_rate"],
            "False negative rate": m["false_negative_rate"],
            "ROC-AUC": m["roc_auc"],
        })
    table = pd.DataFrame(rows)
    table["ROC-AUC"] = pd.to_numeric(table["ROC-AUC"], errors="coerce")  # None -> NaN (shown as n/a)
    return table


def format_metrics_table(table: pd.DataFrame) -> pd.DataFrame:
    """Display copy of metrics_table(): percentages as text, missing ROC-AUC shown as 'n/a'.
    (Rule-based and hybrid detectors give yes/no answers only, so they have no ROC-AUC.)"""
    out = table.copy()
    for col in out.columns:
        if col == "Model":
            continue
        if col == "ROC-AUC":
            out[col] = out[col].map(lambda v: "n/a" if pd.isna(v) else f"{v:.3f}")
        else:
            out[col] = out[col].map(lambda v: f"{v:.2%}")
    return out
