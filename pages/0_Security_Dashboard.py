"""Page 1 - Security Dashboard: headline numbers from the most recent saved analysis."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import charts
from src.config import MODEL_PATH, RESULTS_PATH
from src.database import run_overview, run_summary
from src.ui import page_link, get_dataset, header, kpi, pill, show_chart, show_df

header("Security Dashboard",
       "Overview of the latest saved analysis. NetShield analyses recorded NSL-KDD connection "
       "records - it is an offline analysis tool, not a live network monitor.")

# ---- system status -----------------------------------------------------------------------
_, dataset_name = get_dataset()
status = [
    pill("Model ready", "ok") if Path(MODEL_PATH).exists() else pill("Model missing - train it", "bad"),
    pill("Evaluation report ready", "ok") if Path(RESULTS_PATH).exists() else pill("No evaluation yet", "warn"),
    pill(f"Dataset: {dataset_name}", "ok") if dataset_name else pill("No dataset loaded", "warn"),
]
st.markdown(" &nbsp; ".join(status), unsafe_allow_html=True)
st.write("")

runs = run_overview(limit=50)
if runs.empty:
    st.info("No analyses saved yet. Quick start: **Traffic Analysis** (load data) -> "
            "**Intrusion Detection** (run both detectors, press *Save to history*). "
            "The dashboard fills in automatically.")
    page_link("pages/1_Traffic_Analysis.py", "Start: load a dataset", ":material/upload_file:")
    st.stop()

latest = runs.iloc[0]
summary = run_summary(int(latest["run_id"]))
total, attacks = summary["total"], summary["attack"]
st.caption(f"Latest analysis: run #{int(latest['run_id'])} - {latest['source_name']} - {latest['analysed_at']}")

c = st.columns(4)
kpi(c[0], "Records analysed", f"{total:,}", "in the latest run", "ns-blue")
kpi(c[1], "Normal traffic", f"{summary['normal']:,}", "no detector raised an alarm", "ns-ok")
kpi(c[2], "Attack traffic", f"{attacks:,}", "flagged by rules or ML", "ns-bad")
kpi(c[3], "Attack percentage", f"{attacks / total:.1%}", "of analysed records", "ns-warn")
st.write("")
c = st.columns(4)
kpi(c[0], "Rule-based alerts", f"{summary['rule_attack']:,}", "records flagged by rules")
kpi(c[1], "Random Forest alerts", f"{summary['ml_attack']:,}", "records flagged by ML")
kpi(c[2], "Both agree: attack", f"{summary['both']:,}", "flagged by both methods")
kpi(c[3], "High-risk records", f"{summary['risk'].get('High Risk', 0):,}", "both agree + ML score >= 0.80", "ns-bad")
st.write("")

left, right = st.columns(2)
with left:
    show_chart(charts.donut(["Normal", "Attack"], [summary["normal"], attacks],
                            [charts.NORMAL, charts.ATTACK], "Traffic distribution (final verdict)"))
with right:
    order = ["Low Risk", "Medium Risk", "High Risk"]
    show_chart(charts.bar(order, [summary["risk"].get(r, 0) for r in order], "Records by risk category",
                          colors=[charts.RISK_COLORS[r] for r in order]))

left, right = st.columns(2)
with left:
    show_chart(charts.grouped_metrics(
        pd.DataFrame([
            {"Model": "Rule-Based", "Flagged share": summary["rule_attack"] / total},
            {"Model": "Random Forest", "Flagged share": summary["ml_attack"] / total}]),
        ["Flagged share"], "Share of records flagged by each detector"))
with right:
    if len(runs) > 1:
        show_chart(charts.timeline_fig(runs))
    else:
        st.caption("Save more than one analysis to see the attack-share timeline here.")

st.subheader("Recent analysis activity")
recent = runs.head(8).rename(columns={
    "run_id": "Run", "analysed_at": "Time", "source_name": "Source", "n_records": "Records",
    "attacks": "Attacks", "high_risk": "High risk", "attack_pct": "Attack %"})
show_df(recent)
