"""Page 5 - Attack Analysis: DoS / Probe / R2L / U2R breakdown and history."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import charts
from src.database import get_run_records, run_overview
from src.ui import page_link, header, kpi, show_chart, show_df

header("Attack Analysis",
       "How many attacks of each category are present, and how many did each detector catch?")

# ---- choose the analysis to inspect -------------------------------------------------------------------------
sources: dict[str, pd.DataFrame] = {}
analysis = st.session_state.get("analysis")
if analysis is not None and "true_category" in analysis["results"].columns:
    sources["Current analysis (this session)"] = analysis["results"]
runs = run_overview(limit=50)
for _, r in runs.iterrows():
    sources[f"Run #{r['run_id']} - {r['source_name']} - {r['analysed_at']}"] = int(r["run_id"])

if not sources:
    st.info("Nothing to analyse yet. Run **Intrusion Detection** on a labelled dataset first "
            "(and optionally save it to history).")
    page_link("pages/2_Intrusion_Detection.py", "Go to Intrusion Detection", ":material/policy:")
    st.stop()

choice = st.selectbox("Analysis to inspect", list(sources))
src = sources[choice]
data = src if isinstance(src, pd.DataFrame) else get_run_records(src)
if "true_category" not in data.columns or data["true_category"].isna().all():
    st.warning("This analysis has no dataset labels (the uploaded file had no label column), so category-level "
               "detection rates cannot be computed. Predicted verdicts only:")
    show_chart(charts.donut(["Normal", "Attack"],
                            [(data["final_result"] == "Normal").sum(), (data["final_result"] == "Attack").sum()],
                            [charts.NORMAL, charts.ATTACK], "Predicted traffic"))
    st.stop()

data = data.copy()
data["rule_hit"] = data["rule_result"].eq("Attack")
data["ml_hit"] = data["ml_result"].eq("Attack")
data["any_hit"] = data["final_result"].eq("Attack")

# ---- per-category cards -----------------------------------------------------------------------------------------------
attacks = data[data["true_category"] != "Normal"]
cols = st.columns(4)
for col, cat in zip(cols, ["DoS", "Probe", "R2L", "U2R"]):
    sub = attacks[attacks["true_category"] == cat]
    kpi(col, f"{cat} attacks", f"{len(sub):,}",
        f"RF caught {sub['ml_hit'].mean():.0%} | rules {sub['rule_hit'].mean():.0%}" if len(sub) else "none in this analysis",
        "ns-bad")
st.write("")

left, right = st.columns(2)
with left:
    counts = data["true_category"].value_counts()
    show_chart(charts.donut(counts.index, counts.values,
                            [charts.CATEGORY_COLORS.get(c, "#8b98ad") for c in counts.index],
                            "Distribution by dataset category"))
with right:
    rows = []
    for cat in ["DoS", "Probe", "R2L", "U2R"]:
        sub = attacks[attacks["true_category"] == cat]
        if len(sub):
            rows.append({"cat": cat, "Rule-Based": sub["rule_hit"].mean(), "Random Forest": sub["ml_hit"].mean(),
                         "Hybrid (Rules OR ML)": sub["any_hit"].mean()})
    if rows:
        fig_data = {m: {r["cat"]: {"rate": r[m]} for r in rows} for m in ["Rule-Based", "Random Forest", "Hybrid (Rules OR ML)"]}
        show_chart(charts.category_rates_fig(fig_data, list(fig_data)))
    else:
        st.info("This analysis contains no attack records.")

# ---- detection summary --------------------------------------------------------------------------------------------------------
st.subheader("Detection summary")
summary = []
for cat in ["DoS", "Probe", "R2L", "U2R"]:
    sub = attacks[attacks["true_category"] == cat]
    if len(sub):
        summary.append({"Category": cat, "Records": len(sub), "Rule-based caught": int(sub["rule_hit"].sum()),
                        "Random Forest caught": int(sub["ml_hit"].sum()), "Either caught": int(sub["any_hit"].sum()),
                        "Missed by both": int((~sub["any_hit"]).sum())})
normal = data[data["true_category"] == "Normal"]
if summary:
    show_df(pd.DataFrame(summary))
if len(normal):
    st.caption(f"Normal records in this analysis: {len(normal):,}. False alarms - rule-based: "
               f"{int(normal['rule_hit'].sum()):,} ({normal['rule_hit'].mean():.2%}), Random Forest: "
               f"{int(normal['ml_hit'].sum()):,} ({normal['ml_hit'].mean():.2%}).")

if "triggered_rules" in data.columns:
    fired = attacks.loc[attacks["triggered_rules"].fillna("") != "", ["true_category", "triggered_rules"]]
    if len(fired):
        ex = fired.assign(rule=fired["triggered_rules"].str.split("; ")).explode("rule")
        pivot = ex.groupby(["rule", "true_category"]).size().unstack(fill_value=0)
        st.markdown("**Which rules fired on which attack category**")
        show_df(pivot.reset_index().rename(columns={"rule": "Rule"}))

st.caption("R2L and U2R attacks are rare and look much like normal sessions at connection level, so low "
           "detection rates there are expected for both approaches.")

# ---- history ------------------------------------------------------------------------------------------------------------------------
st.subheader("Historical analysis")
if runs.empty:
    st.caption("No saved runs yet.")
else:
    if len(runs) > 1:
        show_chart(charts.timeline_fig(runs))
    show_df(runs.rename(columns={"run_id": "Run", "analysed_at": "Time", "source_name": "Source",
                                 "n_records": "Records", "attacks": "Attacks", "high_risk": "High risk",
                                 "attack_pct": "Attack %"}))
