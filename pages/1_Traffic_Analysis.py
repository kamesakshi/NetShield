"""Page 2 - Traffic Analysis: load an NSL-KDD file and explore it."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import streamlit as st

from src import charts
from src.config import COLUMN_DOC, SAMPLE_FILE, TEST_FILE
from src.preprocessing import add_labels, class_distribution, clean_features, has_labels, read_nsl_kdd
from src.ui import get_dataset, header, kpi, set_dataset, show_chart, show_df

header("Traffic Analysis",
       "Load an NSL-KDD file (KDDTest+.txt, KDDTrain+.txt or a CSV in the same format) and explore its records.")


def load_into_session(source, name):
    """Read + clean + label, then remember it for the other pages."""
    try:
        raw = read_nsl_kdd(source)
        cleaned, _ = clean_features(raw)
        labelled = add_labels(cleaned)
        set_dataset(labelled, name)
        st.session_state["raw_columns"] = list(raw.columns)
        st.success(f"Loaded **{name}** - {len(labelled):,} records.")
    except (ValueError, FileNotFoundError) as exc:
        st.error(f"Could not load this file: {exc}")


uploaded = st.file_uploader("Upload NSL-KDD file (.txt or .csv)", type=["txt", "csv"])
if uploaded is not None:
    token = (uploaded.name, uploaded.size)
    if st.session_state.get("upload_token") != token:  # only re-parse when the file changes
        st.session_state["upload_token"] = token
        load_into_session(uploaded, uploaded.name)

st.caption("No file at hand? Use a bundled one:")
b1, b2, _ = st.columns([1, 1, 3])
if b1.button("Load sample (300 records)", disabled=not SAMPLE_FILE.exists()):
    load_into_session(SAMPLE_FILE, SAMPLE_FILE.name)
if b2.button("Load KDDTest+ (22,544)", disabled=not TEST_FILE.exists()):
    load_into_session(TEST_FILE, TEST_FILE.name)

df, name = get_dataset()
if df is None:
    st.info("Upload a file to begin.")
    st.stop()

# ---- summary ----------------------------------------------------------------------------------
st.subheader(f"Dataset: {name}")
c = st.columns(4)
kpi(c[0], "Records", f"{len(df):,}", "rows in the file", "ns-blue")
kpi(c[1], "Columns in file", f"{len(st.session_state.get('raw_columns', df.columns)):,}",
    "as uploaded (41 features + optional label/difficulty)")
dist = class_distribution(df)
if dist:
    kpi(c[2], "Normal records", f"{dist['normal']:,}", f"{dist['normal'] / dist['total']:.1%} of file", "ns-ok")
    kpi(c[3], "Attack records", f"{dist['attack']:,}", f"{dist['attack'] / dist['total']:.1%} of file", "ns-bad")
else:
    kpi(c[2], "Labels", "none", "file has no label column")
    kpi(c[3], "Mode", "unlabelled", "detection works; accuracy cannot be measured")

st.subheader("Preview")
preview_cols = [c for c in df.columns if c not in ("binary_label",)]
show_df(df[preview_cols].head(100))
st.caption("First 100 records (after cleaning). `attack_category` and `binary_label` are derived from `label`.")

# ---- distributions -----------------------------------------------------------------------------------------
left, right = st.columns(2)
with left:
    proto = df["protocol_type"].value_counts()
    show_chart(charts.donut(proto.index, proto.values,
                            ["#4c9aff", "#f2a93b", "#b388ff", "#8b98ad", "#3fb950"][:len(proto)],
                            "Protocol distribution"))
with right:
    svc = df["service"].value_counts().head(15)
    show_chart(charts.bar(svc.index, svc.values, f"Top {len(svc)} services (of {df['service'].nunique()})",
                          height=320, ytitle="records"))

if has_labels(df):
    left, right = st.columns(2)
    with left:
        show_chart(charts.donut(["Normal", "Attack"], [dist["normal"], dist["attack"]],
                                [charts.NORMAL, charts.ATTACK], "Normal vs attack"))
    with right:
        cats = dist["by_category"]
        show_chart(charts.bar(list(cats), list(cats.values()), "Records per category",
                              colors=[charts.CATEGORY_COLORS.get(k, "#8b98ad") for k in cats]))
    top_attacks = (df[df["binary_label"] == 1]["label"].value_counts().head(12))
    show_chart(charts.bar(top_attacks.index, top_attacks.values, "Most frequent attack names in this file",
                          color=charts.ATTACK, height=300))

# ---- preprocessing information -------------------------------------------------------------------------------------
st.subheader("Preprocessing information")
_, report = clean_features(df.drop(columns=[c for c in ("attack_category", "binary_label") if c in df.columns]))
st.write(
    "Every file goes through the **same pipeline that was used for training** "
    "(`src/preprocessing.py`):")
st.markdown(
    "1. **Column naming/validation** - the raw files have no header, so official column names are applied; "
    "wrong column counts are rejected.\n"
    "2. **Cleaning** - non-numeric / negative / infinite values and rates outside 0-1 become missing; "
    "missing numeric values are filled with 0 *inside the model pipeline*.\n"
    "3. **Encoding** - `protocol_type`, `service`, `flag` are text-cleaned (stripped and lower-cased, so `SF` is shown as `sf`) and one-hot encoded; categories not seen in training are ignored.\n"
    "4. **Labels** - `label` (attack name) is mapped to Normal/DoS/Probe/R2L/U2R and a binary Normal(0)/Attack(1) target. "
    "`label` and `difficulty` are never used as model inputs.")
c = st.columns(4)
kpi(c[0], "Missing values", f"{report['missing_values']:,}")
kpi(c[1], "Non-numeric values", f"{report['non_numeric_values']:,}")
kpi(c[2], "Negative / out-of-range", f"{report['negative_values'] + report['rate_out_of_range']:,}")
kpi(c[3], "Duplicate rows", f"{report['duplicate_rows']:,}", "counted, not removed")

with st.expander("Column dictionary (all 41 features + label)"):
    show_df(pd.DataFrame(COLUMN_DOC, columns=["Column", "Group", "Meaning"]))
