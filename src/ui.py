"""
ui.py - shared Streamlit helpers (theme, page header, cached loaders, shared state).

Streamlit re-runs a page script from top to bottom on every click. To keep the
uploaded dataset between pages we store it in `st.session_state`, which is a
per-browser-tab dictionary that survives those re-runs.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

# Make `import src....` work no matter which page Streamlit starts from.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import MODEL_PATH, RESULTS_PATH  # noqa: E402
from src.prediction import ModelNotFoundError, load_model  # noqa: E402

CSS = """
<style>
:root { --panel:#111c2e; --border:#1f2d44; --muted:#8b98ad; --accent:#2f81f7; }
.block-container { padding-top: 2.2rem; max-width: 1400px; }
h1, h2, h3 { letter-spacing: .2px; }
[data-testid="stSidebar"] { background:#0a1424; border-right:1px solid var(--border); }
.ns-brand { font-weight:800; font-size:1.35rem; letter-spacing:3px; color:#e6edf7; }
.ns-brand span { color: var(--accent); }
.ns-sub { color: var(--muted); font-size:.78rem; margin-bottom:.6rem; }
.ns-header { border-bottom:1px solid var(--border); padding-bottom:.6rem; margin-bottom:1.1rem; }
.ns-header h1 { margin:0; font-size:1.7rem; }
.ns-header p { margin:.2rem 0 0 0; color: var(--muted); }
.ns-card { background:var(--panel); border:1px solid var(--border); border-radius:10px;
           padding:14px 16px; height:100%; }
.ns-card .label { color:var(--muted); font-size:.74rem; text-transform:uppercase; letter-spacing:1px; }
.ns-card .value { font-size:1.75rem; font-weight:700; margin-top:2px; }
.ns-card .note  { color:var(--muted); font-size:.78rem; }
.ns-ok { color:#3fb950; } .ns-bad { color:#f85149; } .ns-warn { color:#d29922; } .ns-blue { color:#58a6ff; }
.ns-pill { display:inline-block; padding:2px 10px; border-radius:999px; font-size:.75rem; font-weight:600; }
.ns-pill.ok   { background:#12301c; color:#3fb950; border:1px solid #1f5a31; }
.ns-pill.bad  { background:#3a1517; color:#f85149; border:1px solid #6b2428; }
.ns-pill.warn { background:#3a2e12; color:#d29922; border:1px solid #6b5420; }
.ns-alert { background:#2a1214; border:1px solid #6b2428; border-left:4px solid #f85149;
            border-radius:8px; padding:12px 16px; margin:.4rem 0 1rem 0; }
.ns-alert b { color:#ff7b72; }
.ns-footnote { color:var(--muted); font-size:.78rem; }
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def sidebar_brand() -> None:
    with st.sidebar:
        st.markdown('<div class="ns-brand">NET<span>SHIELD</span></div>'
                    '<div class="ns-sub">Network intrusion detection &amp; comparative analysis<br>'
                    'Offline analysis of NSL-KDD records (not live monitoring)</div>',
                    unsafe_allow_html=True)


def header(title: str, subtitle: str = "") -> None:
    inject_theme()
    st.markdown(f'<div class="ns-header"><h1>{title}</h1><p>{subtitle}</p></div>',
                unsafe_allow_html=True)


def page_link(path: str, label: str, icon: str | None = None) -> None:
    """st.page_link only works when the page is started through app.py; fall back to text."""
    try:
        st.page_link(path, label=label, icon=icon)
    except Exception:
        st.caption(f"Open **{label}** from the sidebar.")


def kpi(col, label: str, value, note: str = "", css: str = "") -> None:
    col.markdown(f'<div class="ns-card"><div class="label">{label}</div>'
                 f'<div class="value {css}">{value}</div><div class="note">{note}</div></div>',
                 unsafe_allow_html=True)


def pill(text: str, kind: str = "ok") -> str:
    return f'<span class="ns-pill {kind}">{text}</span>'


# -- version-proof wrappers (newer Streamlit renamed use_container_width) -------------
def show_chart(fig, key: str | None = None) -> None:
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:
        st.plotly_chart(fig, use_container_width=True, key=key)


def show_df(df: pd.DataFrame, **kwargs) -> None:
    try:
        st.dataframe(df, width="stretch", hide_index=True, **kwargs)
    except TypeError:
        st.dataframe(df, use_container_width=True, hide_index=True, **kwargs)


# -- cached resources -------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading trained model ...")
def get_model():
    return load_model(MODEL_PATH)


@st.cache_data(show_spinner=False)
def get_results():
    """The evaluation numbers saved by `python -m src.train_model`."""
    if not Path(RESULTS_PATH).exists():
        return None
    return json.loads(Path(RESULTS_PATH).read_text(encoding="utf-8"))


def require_model():
    """Return the model bundle, or show a friendly fix (with a train button) and stop."""
    try:
        return get_model()
    except ModelNotFoundError:
        st.error("No trained model found yet.")
        st.write("Train it once from a terminal:  `python -m src.train_model`  "
                 "(takes about 1-2 minutes), or press the button below.")
        if st.button("Train model now"):
            from src import train_model
            with st.spinner("Training ... please wait"):
                train_model.main(["--skip-cv"])
            get_model.clear(); get_results.clear()
            st.success("Training finished. Reload the page.")
        st.stop()
    except Exception as exc:  # corrupted file or scikit-learn version mismatch
        st.error(f"The saved model could not be loaded: {exc}")
        st.write("Delete `models/intrusion_model.pkl` and run `python -m src.train_model` again.")
        st.stop()


def require_results():
    results = get_results()
    if results is None:
        st.warning("No evaluation results found. Run `python -m src.train_model` first.")
        st.stop()
    return results


# -- shared dataset state ----------------------------------------------------------------
def set_dataset(df: pd.DataFrame, name: str) -> None:
    st.session_state["dataset"] = df
    st.session_state["dataset_name"] = name
    st.session_state.pop("analysis", None)  # old results no longer match the new data


def get_dataset():
    return st.session_state.get("dataset"), st.session_state.get("dataset_name")


def require_dataset():
    df, name = get_dataset()
    if df is None:
        st.info("No dataset loaded yet. Open **Traffic Analysis** and upload an NSL-KDD file "
                "(for example `data/KDDTest+.txt` or `sample_data/sample_traffic.csv`).")
        page_link("pages/1_Traffic_Analysis.py", "Go to Traffic Analysis", ":material/upload_file:")
        st.stop()
    return df, name
