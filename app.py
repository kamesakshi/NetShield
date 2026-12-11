"""
app.py - NetShield entry point.   Start with:   streamlit run app.py

It only sets the page look and builds the sidebar navigation. Each page is a
separate file inside the pages/ folder.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import streamlit as st

st.set_page_config(page_title="NetShield", page_icon=":material/shield:", layout="wide")

from src.ui import inject_theme, sidebar_brand  # noqa: E402

inject_theme()
sidebar_brand()

navigation = st.navigation([
    st.Page("pages/0_Security_Dashboard.py", title="Security Dashboard", icon=":material/dashboard:", default=True),
    st.Page("pages/1_Traffic_Analysis.py", title="Traffic Analysis", icon=":material/upload_file:"),
    st.Page("pages/2_Intrusion_Detection.py", title="Intrusion Detection", icon=":material/policy:"),
    st.Page("pages/3_Model_Performance.py", title="Model Performance", icon=":material/monitoring:"),
    st.Page("pages/4_Attack_Analysis.py", title="Attack Analysis", icon=":material/bug_report:"),
    st.Page("pages/5_Scan_History.py", title="Scan History", icon=":material/history:"),
])
navigation.run()
