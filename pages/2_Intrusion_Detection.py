"""Page 3 - Intrusion Detection: run the rule engine and the Random Forest on selected records."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
import streamlit as st

from src import charts
from src.database import save_run
from src.prediction import analyse
from src.rule_engine import RuleEngine, default_rules
from src.ui import header, kpi, pill, require_dataset, require_model, show_chart, show_df

header("Intrusion Detection",
       "Run the rule-based detector and the Random Forest on the same records and compare their verdicts.")

bundle = require_model()
df, source_name = require_dataset()

# ---- 1. choose records ---------------------------------------------------------------------------------
st.subheader("1. Select records")
mode = st.radio("Which records?", ["All records", "First N records", "Random sample",
                                   "Record number range", "Specific record numbers"], horizontal=True)
n_total = len(df)
selected_idx = None
try:
    if mode == "All records":
        selected_idx = np.arange(n_total)
    elif mode == "First N records":
        n = st.number_input("N", 1, n_total, min(500, n_total))
        selected_idx = np.arange(int(n))
    elif mode == "Random sample":
        n = st.number_input("Sample size", 1, n_total, min(1000, n_total))
        selected_idx = np.sort(np.random.default_rng(42).choice(n_total, int(n), replace=False))
        st.caption("Fixed random seed, so the same sample is chosen every time.")
    elif mode == "Record number range":
        lo, hi = st.slider("Record numbers (0-based)", 0, n_total - 1, (0, min(999, n_total - 1)))
        selected_idx = np.arange(lo, hi + 1)
    else:
        text = st.text_input("Comma-separated record numbers (0-based), e.g. 0, 5, 17", "0, 1, 2")
        selected_idx = np.array(sorted({int(t) for t in text.replace(" ", "").split(",") if t != ""}))
        if len(selected_idx) == 0 or selected_idx.min() < 0 or selected_idx.max() >= n_total:
            raise ValueError(f"Record numbers must be between 0 and {n_total - 1}.")
except ValueError as exc:
    st.error(f"Invalid selection: {exc}")
    st.stop()
st.write(f"**{len(selected_idx):,}** record(s) selected from **{source_name}**.")

# ---- 2. rule configuration -------------------------------------------------------------------------------
with st.expander("Rule set and thresholds (configurable)"):
    st.caption("Each rule is an IF-condition over NSL-KDD features. Change a threshold or switch a rule off, "
               "then run the detection again. Defaults were chosen from the training file only.")
    overrides, disabled = {}, set()
    for rule in default_rules():
        cols = st.columns([2.2, 3, 2])
        with cols[0]:
            on = st.checkbox(rule.name, True, key=f"on_{rule.name}")
            st.caption(f"Aimed at: {rule.targets}")
        cols[1].markdown(f"**{rule.description}**  \n`{rule.condition}`  \n_{rule.assumption}_")
        if not on:
            disabled.add(rule.name)
        with cols[2]:
            for key, default in rule.params.items():
                step = 0.05 if "rate" in key else 1.0
                value = st.number_input(key, value=float(default), step=step, key=f"{rule.name}_{key}")
                if value != float(default):
                    overrides.setdefault(rule.name, {})[key] = value
        st.divider()

# ---- 3. run ------------------------------------------------------------------------------------------------------
st.subheader("2. Run detection")
if st.button("Run rule-based + Random Forest detection", type="primary"):
    try:
        engine = RuleEngine(overrides=overrides, disabled=disabled)
        subset = df.iloc[selected_idx]
        with st.spinner("Analysing ..."):
            result = analyse(subset, bundle, engine)
        result["record_id"] = selected_idx  # keep the ORIGINAL row number of the file
        if "label" in subset.columns:
            result["actual_label"] = subset["label"].to_numpy()
            result["true_category"] = subset["attack_category"].to_numpy()
            result["true_binary"] = subset["binary_label"].to_numpy()
        st.session_state["analysis"] = {"results": result, "source": source_name, "saved_run": None}
    except (ValueError, KeyError) as exc:
        st.error(f"Detection failed: {exc}")

analysis = st.session_state.get("analysis")
if analysis is None:
    st.info("Choose records and press the button above.")
    st.stop()

res = analysis["results"]
n = len(res)
n_attack = int((res["final_result"] == "Attack").sum())
n_high = int((res["risk"] == "High Risk").sum())

# ---- 4. results ---------------------------------------------------------------------------------------------------------
st.subheader("3. Results")
if n_attack:
    st.markdown(f'<div class="ns-alert"><b>ALERT</b> - {n_attack:,} of {n:,} records '
                f'({n_attack / n:.1%}) were flagged as <b>Attack</b>; {n_high:,} are <b>High Risk</b> '
                f'(both detectors agree and the ML score is at least 0.80).</div>', unsafe_allow_html=True)
else:
    st.success("No attacks detected in the selected records.")

c = st.columns(5)
kpi(c[0], "Records analysed", f"{n:,}", "", "ns-blue")
kpi(c[1], "Rule-based: attack", f"{(res['rule_result'] == 'Attack').sum():,}", "")
kpi(c[2], "Random Forest: attack", f"{(res['ml_result'] == 'Attack').sum():,}", "")
kpi(c[3], "Final: attack", f"{n_attack:,}", "rules OR ML", "ns-bad")
kpi(c[4], "High risk", f"{n_high:,}", "", "ns-bad")
st.write("")

left, right = st.columns(2)
with left:
    show_chart(charts.donut(["Normal", "Attack"], [n - n_attack, n_attack],
                            [charts.NORMAL, charts.ATTACK], "Final verdict"))
with right:
    rule_counts = res.loc[res["triggered_rules"] != "", "triggered_rules"].str.split("; ").explode().value_counts()
    if len(rule_counts):
        show_chart(charts.bar(rule_counts.index, rule_counts.values, "Triggered rules", color=charts.RULE,
                              horizontal=True))
    else:
        st.info("No rule was triggered.")

# comparison against dataset labels, if the file has them
if "true_binary" in res.columns:
    from src.evaluation import compute_metrics, metrics_table
    truth = res["true_binary"]
    live = {
        "Rule-Based": compute_metrics(truth, res["rule_result"].eq("Attack")),
        "Random Forest": compute_metrics(truth, res["ml_result"].eq("Attack"), res["ml_score"]),
        "Hybrid (Rules OR ML)": compute_metrics(truth, res["final_result"].eq("Attack")),
    }
    st.session_state["analysis"]["live_metrics"] = live
    st.markdown("**Agreement with the dataset's own labels (this selection)**")
    table = metrics_table(live).drop(columns=["ROC-AUC", "False negative rate", "Detection rate"])
    show_df(table.style.format({c: "{:.3f}" for c in table.columns if c != "Model"}))
    st.caption("More charts (confusion matrices, ROC) are on the Model Performance page.")

# ---- results table ----------------------------------------------------------------------------------------------------------
st.markdown("**Record-level results**")
f1, f2, f3 = st.columns(3)
verdict = f1.selectbox("Final verdict", ["All", "Attack", "Normal"])
risk = f2.selectbox("Risk", ["All", "High Risk", "Medium Risk", "Low Risk"])
limit = f3.selectbox("Rows to show", [100, 500, 1000, 5000], index=0)

view = res
if verdict != "All":
    view = view[view["final_result"] == verdict]
if risk != "All":
    view = view[view["risk"] == risk]
columns = ["record_id", "actual_label", "rule_result", "triggered_rules", "ml_result", "ml_score",
           "final_result", "risk"]
columns = [c for c in columns if c in view.columns]
shown = view[columns].head(limit).rename(columns={
    "record_id": "Record", "actual_label": "Actual (dataset)", "rule_result": "Rule-based",
    "triggered_rules": "Triggered rules", "ml_result": "Random Forest", "ml_score": "ML score",
    "final_result": "Final", "risk": "Risk"})
st.caption(f"{len(view):,} matching record(s); showing {len(shown):,}.")
show_df(shown, column_config={"ML score": st.column_config.ProgressColumn(
    "ML score", min_value=0.0, max_value=1.0, format="%.3f")})

# ---- single record drill-down --------------------------------------------------------------------------------------------------------
if len(view):
    st.markdown("**Inspect one record**")
    pick = st.selectbox("Record number", view["record_id"].head(limit).tolist())
    row = res[res["record_id"] == pick].iloc[0]
    kind = "bad" if row["final_result"] == "Attack" else "ok"
    st.markdown(f"Record **{pick}**: {pill(row['final_result'], kind)} &nbsp; {pill(row['risk'], 'warn')}",
                unsafe_allow_html=True)
    info = {r.name: r for r in default_rules()}
    if row["triggered_rules"]:
        for rule_name in row["triggered_rules"].split("; "):
            st.write(f"- **{rule_name}** - {info[rule_name].description} (`{info[rule_name].condition}`)")
    else:
        st.write("- No rule triggered.")
    st.write(f"- Random Forest says **{row['ml_result']}** with attack score **{row['ml_score']:.3f}**.")
    if "actual_label" in row:
        st.write(f"- Dataset label: **{row['actual_label']}** ({row['true_category']}).")

# ---- how risk works + save ------------------------------------------------------------------------------------------------------------
with st.expander("How is the risk category assigned?"):
    st.markdown(
        "| Risk | Condition |\n|---|---|\n"
        "| **High Risk** | Rule engine says Attack **and** Random Forest says Attack **and** ML score >= 0.80 |\n"
        "| **Medium Risk** | At least one of the two detectors says Attack (but not the High case) |\n"
        "| **Low Risk** | Neither detector raised an alarm |\n\n"
        "The *ML score* is the Random Forest's confidence for this record (share of trees voting 'attack'). "
        "It is **not** the real-world probability that an attack happened, and the risk level is a triage "
        "aid for analysts, not a guarantee.")

st.subheader("4. Save")
if analysis.get("saved_run"):
    st.success(f"Saved as run #{analysis['saved_run']} - see the Scan History page.")
elif st.button("Save this analysis to history"):
    run_id = save_run(res, analysis["source"], true_category=res["true_category"] if "true_category" in res else None)
    st.session_state["analysis"]["saved_run"] = run_id
    st.rerun()
