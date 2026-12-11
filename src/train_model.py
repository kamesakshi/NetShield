"""
train_model.py - train, evaluate and save everything. Run it ONCE:

        python -m src.train_model

What it does (in order):
  1. Loads KDDTrain+ (for training) and KDDTest+ (kept untouched for the final test).
  2. 5-fold STRATIFIED cross-validation on the training file only (honest estimate).
  3. Fits Random Forest (main model) and Logistic Regression (baseline) on the
     training file only.
  4. Evaluates Random Forest, Logistic Regression, the rule engine and a hybrid
     (rules OR ML) on the SAME KDDTest+ records.
  5. Saves  models/intrusion_model.pkl , reports/evaluation_results.json ,
     reports/evaluation_report.png
Every number comes from real predictions - nothing is typed in by hand.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate

from src.config import (
    FEATURE_COLUMNS, MODEL_PATH, RANDOM_STATE, REPORT_PNG, REPORTS_DIR, RESULTS_PATH,
    TEST_FILE, TRAIN_FILE,
)
from src.evaluation import category_detection, compute_metrics, roc_points, time_it
from src.preprocessing import (
    add_labels, build_pipeline, class_distribution, clean_features, prepare_features,
    read_nsl_kdd,
)
from src.rule_engine import RuleEngine

RF_PARAMS = dict(n_estimators=100, n_jobs=-1, random_state=RANDOM_STATE)


def load_labelled(path) -> pd.DataFrame:
    df = read_nsl_kdd(path)
    df, _ = clean_features(df)
    df = add_labels(df)
    if "binary_label" not in df.columns:
        raise ValueError(f"{path} has no label column; cannot train/evaluate.")
    return df


def aggregate_importance(pipeline) -> list[dict]:
    """Random Forest importances are per ENCODED column (e.g. service_http).
    We add the one-hot columns back together so the chart shows original features."""
    names = pipeline.named_steps["preprocess"].get_feature_names_out()
    importances = pipeline.named_steps["model"].feature_importances_
    totals: dict[str, float] = {}
    for name, value in zip(names, importances):
        if name.startswith("num__"):
            original = name[len("num__"):]
        else:  # cat__service_http -> service
            body = name[len("cat__"):]
            original = next((c for c in ("protocol_type", "service", "flag")
                             if body.startswith(c + "_")), body)
        totals[original] = totals.get(original, 0.0) + float(value)
    return [{"feature": k, "importance": v}
            for k, v in sorted(totals.items(), key=lambda kv: -kv[1])]


def make_report_png(results: dict, path: Path) -> None:
    """One-page summary picture used in the README (matplotlib, no display needed)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    models = results["models"]
    names = list(models)
    fig, axes = plt.subplots(2, 3, figsize=(17, 9))
    fig.suptitle("NetShield - evaluation on KDDTest+ (held-out)", fontsize=15, weight="bold")

    ax = axes[0, 0]
    metrics = ["accuracy", "precision", "recall", "f1"]
    width = 0.8 / len(names)
    for i, n in enumerate(names):
        ax.bar(np.arange(4) + i * width, [models[n][m] for m in metrics], width, label=n)
    ax.set_xticks(np.arange(4) + width * (len(names) - 1) / 2)
    ax.set_xticklabels(["Accuracy", "Precision", "Recall", "F1"])
    ax.set_ylim(0, 1.05); ax.set_title("Metrics"); ax.legend(fontsize=7)

    for ax, n in zip([axes[0, 1], axes[0, 2]], ["Random Forest", "Rule-Based"]):
        cm = np.array(models[n]["confusion_matrix"])
        ax.imshow(cm, cmap="Blues")
        for (i, j), v in np.ndenumerate(cm):
            ax.text(j, i, f"{v:,}", ha="center", va="center",
                    color="white" if v > cm.max() / 2 else "black")
        ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
        ax.set_xticklabels(["Normal", "Attack"]); ax.set_yticklabels(["Normal", "Attack"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"Confusion matrix - {n}")

    ax = axes[1, 0]
    for n in ("Random Forest", "Logistic Regression"):
        roc = models[n].get("roc")
        if roc:
            ax.plot(roc["fpr"], roc["tpr"], label=f"{n} (AUC {models[n]['roc_auc']:.3f})")
    for n in ("Rule-Based",):
        m = models[n]
        ax.scatter([m["false_positive_rate"]], [m["detection_rate"]], marker="s", s=60, label=n)
    ax.plot([0, 1], [0, 1], "k--", lw=0.8); ax.set_xlabel("False positive rate")
    ax.set_ylabel("Detection rate"); ax.set_title("ROC"); ax.legend(fontsize=7)

    ax = axes[1, 1]
    top = results["feature_importance"][:10][::-1]
    ax.barh([t["feature"] for t in top], [t["importance"] for t in top])
    ax.set_title("Random Forest - top 10 features")

    ax = axes[1, 2]
    cats = ["DoS", "Probe", "R2L", "U2R"]
    for i, n in enumerate(["Rule-Based", "Random Forest"]):
        vals = [results["per_category"][n].get(c, {}).get("rate", 0) for c in cats]
        ax.bar(np.arange(4) + i * 0.4, vals, 0.4, label=n)
    ax.set_xticks(np.arange(4) + 0.2); ax.set_xticklabels(cats)
    ax.set_ylim(0, 1.05); ax.set_title("Detection rate per attack category"); ax.legend(fontsize=8)

    fig.tight_layout(rect=[0, 0, 1, 0.95])
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv=None) -> dict:
    parser = argparse.ArgumentParser(description="Train and evaluate NetShield")
    parser.add_argument("--skip-cv", action="store_true", help="skip cross-validation (faster)")
    args = parser.parse_args(argv)

    for f in (TRAIN_FILE, TEST_FILE):
        if not Path(f).exists():
            sys.exit(f"Missing dataset file: {f}\nSee README -> 'Download the dataset'.")

    print("[1/6] Loading data ...")
    train, test = load_labelled(TRAIN_FILE), load_labelled(TEST_FILE)
    X_train, y_train = prepare_features(train), train["binary_label"]
    X_test, y_test = prepare_features(test), test["binary_label"]
    print(f"      train: {len(train):,} rows | test: {len(test):,} rows")

    results: dict = {
        "meta": {
            "trained_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "sklearn_version": sklearn.__version__,
            "random_forest_params": {k: v for k, v in RF_PARAMS.items() if k != "n_jobs"},
            "train_file": Path(TRAIN_FILE).name, "test_file": Path(TEST_FILE).name,
            "train_distribution": class_distribution(train),
            "test_distribution": class_distribution(test),
            "n_features": len(FEATURE_COLUMNS),
        },
        "models": {}, "per_category": {},
    }

    # ---- cross-validation on TRAIN only ----------------------------------------
    if not args.skip_cv:
        print("[2/6] 5-fold stratified cross-validation on the training file ...")
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
        scores = cross_validate(
            build_pipeline(RandomForestClassifier(**RF_PARAMS)), X_train, y_train, cv=cv,
            scoring=["accuracy", "precision", "recall", "f1", "roc_auc"])
        results["meta"]["cross_validation"] = {
            m: {"mean": float(np.mean(scores[f"test_{m}"])), "std": float(np.std(scores[f"test_{m}"]))}
            for m in ["accuracy", "precision", "recall", "f1", "roc_auc"]}
        print("      CV accuracy: {mean:.4f} +/- {std:.4f}".format(**results["meta"]["cross_validation"]["accuracy"]))
    else:
        print("[2/6] Cross-validation skipped.")

    # ---- final fit on the whole training file -------------------------------------
    print("[3/6] Training Random Forest and Logistic Regression ...")
    rf = build_pipeline(RandomForestClassifier(**RF_PARAMS)).fit(X_train, y_train)
    lr = build_pipeline(LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
                        scale=True).fit(X_train, y_train)

    # ---- evaluation on the untouched test file ------------------------------------
    print("[4/6] Evaluating all detectors on KDDTest+ ...")
    engine = RuleEngine()
    rf_secs, rf_proba = time_it(lambda: rf.predict_proba(X_test)[:, 1])
    lr_secs, lr_proba = time_it(lambda: lr.predict_proba(X_test)[:, 1])
    rule_secs, rule_out = time_it(lambda: engine.detect(X_test))

    rf_pred = (rf_proba >= 0.5).astype(int)
    lr_pred = (lr_proba >= 0.5).astype(int)
    rule_pred = (rule_out["rule_result"] == "Attack").astype(int).to_numpy()
    hybrid_pred = np.maximum(rf_pred, rule_pred)

    n = len(X_test)
    detectors = {
        "Rule-Based": (rule_pred, None, rule_secs),
        "Random Forest": (rf_pred, rf_proba, rf_secs),
        "Logistic Regression": (lr_pred, lr_proba, lr_secs),
        "Hybrid (Rules OR ML)": (hybrid_pred, None, rule_secs + rf_secs),
    }
    for name, (pred, score, secs) in detectors.items():
        m = compute_metrics(y_test, pred, score)
        m["detect_seconds_total"] = secs
        m["detect_microseconds_per_record"] = secs / n * 1e6
        if score is not None:
            m["roc"] = roc_points(y_test, score)
        results["models"][name] = m
        results["per_category"][name] = category_detection(test["attack_category"], pred)

    # Per-attack-name detail: was the attack type present in training?
    seen = set(train["label"])
    rows = []
    for attack, grp in test[test["binary_label"] == 1].groupby("label"):
        idx = grp.index
        rows.append({
            "attack": attack, "category": grp["attack_category"].iloc[0], "n_test": int(len(grp)),
            "seen_in_training": attack in seen,
            "rule_detection_rate": float(rule_pred[idx].mean()),
            "rf_detection_rate": float(rf_pred[idx].mean()),
        })
    results["per_attack_type"] = sorted(rows, key=lambda r: -r["n_test"])
    unseen = test[(test["binary_label"] == 1) & (~test["label"].isin(seen))].index
    results["meta"]["unseen_attack_records_in_test"] = int(len(unseen))
    if len(unseen):
        results["meta"]["unseen_attack_rf_detection_rate"] = float(rf_pred[unseen].mean())
        results["meta"]["unseen_attack_rule_detection_rate"] = float(rule_pred[unseen].mean())

    # How often each rule fires on the test set, and how precise it is
    fired = engine.evaluate(X_test)
    results["rule_firing"] = [{
        "rule": r.name, "targets": r.targets, "fired": int(fired[r.name].sum()),
        "attack_share_when_fired": float(y_test[fired[r.name].to_numpy()].mean())
        if fired[r.name].any() else None,
    } for r in engine.rules]

    results["feature_importance"] = aggregate_importance(rf)

    # ---- save ------------------------------------------------------------------------
    print("[5/6] Saving model and results ...")
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"pipeline": rf, "metadata": {
        "trained_at": results["meta"]["trained_at"], "sklearn_version": sklearn.__version__,
        "n_train": int(len(train)), "feature_columns": FEATURE_COLUMNS,
        "params": results["meta"]["random_forest_params"]}}, MODEL_PATH, compress=3)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("[6/6] Drawing evaluation_report.png ...")
    make_report_png(results, REPORT_PNG)

    print("\n=== Results on KDDTest+ (held-out) ===")
    print(f"{'Detector':24s} {'Acc':>7s} {'Prec':>7s} {'Recall':>7s} {'F1':>7s} {'FPR':>7s}")
    for name, m in results["models"].items():
        print(f"{name:24s} {m['accuracy']:7.4f} {m['precision']:7.4f} {m['recall']:7.4f} "
              f"{m['f1']:7.4f} {m['false_positive_rate']:7.4f}")
    print(f"\nSaved: {MODEL_PATH}\n       {RESULTS_PATH}\n       {REPORT_PNG}")
    return results


if __name__ == "__main__":
    main()
