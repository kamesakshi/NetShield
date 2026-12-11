"""Page 4 - Model Performance: rule-based vs Random Forest, on the held-out KDDTest+ file."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import charts
from src.evaluation import format_metrics_table, metrics_table
from src.ui import header, kpi, require_results, show_chart, show_df

header("Model Performance",
       "All numbers below were computed by `src/train_model.py` from real predictions on the held-out "
       "KDDTest+ file. Nothing is typed in by hand.")

R = require_results()
models, meta = R["models"], R["meta"]
table = metrics_table(models)

tab_cmp, tab_cm, tab_rf, tab_cat, tab_rules, tab_live = st.tabs(
    ["Comparison", "Confusion matrices", "Random Forest", "Attack categories", "Rule analysis", "Current run"])

# ------------------------------------------------------------------------------------------------------------
with tab_cmp:
    test_dist, train_dist = meta["test_distribution"], meta["train_distribution"]
    st.caption(f"Trained on {meta['train_file']} ({train_dist['total']:,} records) - evaluated on "
               f"{meta['test_file']} ({test_dist['total']:,} records: {test_dist['normal']:,} normal, "
               f"{test_dist['attack']:,} attack). Trained at {meta['trained_at']}.")
    show_df(format_metrics_table(table))
    left, right = st.columns(2)
    with left:
        show_chart(charts.grouped_metrics(table, ["Accuracy", "Precision", "Recall", "F1-score"],
                                          "Accuracy, precision, recall, F1"))
    with right:
        show_chart(charts.grouped_metrics(table, ["Detection rate", "False positive rate", "False negative rate"],
                                          "Detection rate and error rates"))
    show_chart(charts.roc_fig(models))

    st.markdown("**Detection time** (batch of "
                f"{test_dist['total']:,} records, median of 3 runs on the machine that trained the model)")
    timing = pd.DataFrame([{"Detector": n, "Total (s)": m["detect_seconds_total"],
                            "Per record (microseconds)": m["detect_microseconds_per_record"]}
                           for n, m in models.items()])
    show_df(timing.style.format({"Total (s)": "{:.4f}", "Per record (microseconds)": "{:.1f}"}))
    st.caption("Timing depends on the computer and on batch size (the Random Forest uses all CPU cores). "
               "Treat it as a rough indication, not a benchmark.")

    if "cross_validation" in meta:
        cv = meta["cross_validation"]
        st.markdown("**Why is cross-validation higher than the test score?**")
        st.write(f"5-fold cross-validation inside the training file gave accuracy "
                 f"{cv['accuracy']['mean']:.2%} (+/- {cv['accuracy']['std']:.2%}), but on KDDTest+ the Random "
                 f"Forest reaches {models['Random Forest']['accuracy']:.2%}. The test file was deliberately built to be "
                 f"harder: it has a different attack mix and {meta['unseen_attack_records_in_test']:,} attack records of "
                 f"types that never appear in training. Cross-validation only measures performance on *familiar* "
                 f"traffic, so the KDDTest+ result is the honest one to quote.")

    rf, rb = models["Random Forest"], models["Rule-Based"]
    st.subheader("Reading the comparison")
    st.markdown(
        f"- **Rule-based** (accuracy {rb['accuracy']:.1%}, recall {rb['recall']:.1%}, false-positive rate "
        f"{rb['false_positive_rate']:.1%}): transparent - every alert names the rule that fired - and needs no training. "
        f"It only detects what its rules describe.\n"
        f"- **Random Forest** (accuracy {rf['accuracy']:.1%}, recall {rf['recall']:.1%}, false-positive rate "
        f"{rf['false_positive_rate']:.1%}): learns patterns from {train_dist['total']:,} labelled records, but is a "
        f"black box and depends on the attacks seen during training.\n"
        f"- The **hybrid** column flags a record when either detector does; see its recall versus false-positive "
        f"rate to judge the trade-off.\n"
        f"- Which method is 'better' depends on the metric: compare the rows above rather than relying on accuracy alone.")

# ------------------------------------------------------------------------------------------------------------
with tab_cm:
    names = list(models)
    c1, c2 = st.columns(2)
    a = c1.selectbox("Left", names, index=names.index("Rule-Based"))
    b = c2.selectbox("Right", names, index=names.index("Random Forest"))
    with c1:
        show_chart(charts.confusion_matrix_fig(models[a]["confusion_matrix"], f"{a}"), key="cm_a")
    with c2:
        show_chart(charts.confusion_matrix_fig(models[b]["confusion_matrix"], f"{b}"), key="cm_b")
    st.caption("Rows = actual class, columns = predicted class. Top-right = false alarms (normal flagged as attack); "
               "bottom-left = missed attacks.")

# ------------------------------------------------------------------------------------------------------------
with tab_rf:
    c = st.columns(4)
    kpi(c[0], "Accuracy", f"{rf['accuracy']:.2%}", "KDDTest+", "ns-blue")
    kpi(c[1], "Precision", f"{rf['precision']:.2%}", "flagged records that were attacks")
    kpi(c[2], "Recall", f"{rf['recall']:.2%}", "attacks that were caught")
    kpi(c[3], "F1-score", f"{rf['f1']:.2%}", "balance of precision and recall")
    st.write("")
    left, right = st.columns([3, 2])
    with left:
        show_chart(charts.feature_importance_fig(R["feature_importance"]))
    with right:
        st.markdown("**Random Forest settings**")
        st.json(meta["random_forest_params"])
        if "cross_validation" in meta:
            st.markdown("**5-fold cross-validation (training file)**")
            show_df(pd.DataFrame([{"Metric": k, "Mean": v["mean"], "Std": v["std"]}
                                  for k, v in meta["cross_validation"].items()]
                                 ).style.format({"Mean": "{:.4f}", "Std": "{:.4f}"}))
    st.caption("Importance = how much a feature helps the trees separate normal from attack. "
               "One-hot columns (e.g. every `service` value) are added back together per original feature. "
               "High importance shows association in this dataset, not cause.")

# ------------------------------------------------------------------------------------------------------------
with tab_cat:
    show_chart(charts.category_rates_fig(R["per_category"], ["Rule-Based", "Random Forest", "Hybrid (Rules OR ML)"]))
    st.markdown("**Per attack name in KDDTest+**")
    pa = pd.DataFrame(R["per_attack_type"]).rename(columns={
        "attack": "Attack", "category": "Category", "n_test": "Test records",
        "seen_in_training": "In training?", "rule_detection_rate": "Rule-based detected",
        "rf_detection_rate": "Random Forest detected"})
    show_df(pa.style.format({"Rule-based detected": "{:.1%}", "Random Forest detected": "{:.1%}"}))
    if "unseen_attack_rf_detection_rate" in meta:
        st.info(f"Attack records in KDDTest+ whose attack name is absent from training: "
                f"{meta['unseen_attack_records_in_test']:,}. Random Forest detects "
                f"{meta['unseen_attack_rf_detection_rate']:.1%} of them; the rule engine "
                f"{meta['unseen_attack_rule_detection_rate']:.1%}.")

# ------------------------------------------------------------------------------------------------------------
with tab_rules:
    rf_rows = pd.DataFrame(R["rule_firing"]).rename(columns={
        "rule": "Rule", "targets": "Aimed at", "fired": "Times fired (KDDTest+)",
        "attack_share_when_fired": "Share that were real attacks"})
    show_df(rf_rows.style.format({"Share that were real attacks": "{:.1%}"}, na_rep="-"))
    st.caption("A rule with a low 'share that were real attacks' produces many false alarms; "
               "a rule that rarely fires cannot catch much.")

# ------------------------------------------------------------------------------------------------------------
with tab_live:
    analysis = st.session_state.get("analysis")
    live = analysis.get("live_metrics") if analysis else None
    if not live:
        st.info("Run **Intrusion Detection** on a labelled dataset (e.g. KDDTest+ or the sample file) "
                "to compare the two detectors on your current selection here.")
    else:
        st.caption(f"Comparison on the records you just analysed ({analysis['source']}), using the dataset's own labels.")
        live_table = metrics_table(live)
        show_df(format_metrics_table(live_table))
        c1, c2 = st.columns(2)
        with c1:
            show_chart(charts.confusion_matrix_fig(live["Rule-Based"]["confusion_matrix"], "Rule-Based (current run)"), key="lc1")
        with c2:
            show_chart(charts.confusion_matrix_fig(live["Random Forest"]["confusion_matrix"], "Random Forest (current run)"), key="lc2")
        show_chart(charts.grouped_metrics(live_table, ["Accuracy", "Precision", "Recall", "F1-score"],
                                          "Current run: metric comparison"), key="lc3")
