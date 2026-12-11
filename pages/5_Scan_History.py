"""Page 6 - Scan History: browse, filter, export and delete saved analyses (SQLite)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st

from src.database import clear_history, delete_run, run_overview, search_history
from src.ui import header, show_df

header("Scan History", "Every analysis you saved is stored locally in SQLite (data/netshield_history.db).")

runs = run_overview(limit=200)
if runs.empty:
    st.info("History is empty. Run **Intrusion Detection** and press *Save this analysis to history*.")
    st.stop()

st.subheader("Saved runs")
show_df(runs.rename(columns={"run_id": "Run", "analysed_at": "Time", "source_name": "Source",
                             "n_records": "Records", "attacks": "Attacks", "high_risk": "High risk",
                             "attack_pct": "Attack %"}))

st.subheader("Browse records")
c1, c2, c3, c4 = st.columns(4)
run_choice = c1.selectbox("Run", ["All runs"] + runs["run_id"].tolist())
verdict = c2.selectbox("Final verdict", ["All", "Attack", "Normal"])
risk = c3.selectbox("Risk", ["All", "High Risk", "Medium Risk", "Low Risk"])
limit = c4.selectbox("Max rows", [200, 1000, 5000, 20000], index=1)

records = search_history(
    run_id=None if run_choice == "All runs" else int(run_choice),
    final_result=None if verdict == "All" else verdict,
    risk=None if risk == "All" else risk, limit=limit)
st.caption(f"{len(records):,} record(s) shown (newest first).")
show_df(records.rename(columns={
    "run_id": "Run", "analysed_at": "Time", "record_id": "Record", "final_result": "Final",
    "rule_result": "Rule-based", "ml_result": "Random Forest", "ml_score": "ML score",
    "triggered_rules": "Triggered rules", "risk": "Risk"}))
st.download_button("Download shown records (CSV)", records.to_csv(index=False).encode("utf-8"),
                   "netshield_history.csv", "text/csv")

with st.expander("Manage history"):
    target = st.selectbox("Delete one run", runs["run_id"].tolist(), key="del_run")
    if st.button("Delete selected run"):
        delete_run(int(target))
        st.rerun()
    confirm = st.checkbox("I understand this removes ALL saved history")
    if st.button("Clear all history", disabled=not confirm):
        clear_history()
        st.rerun()
