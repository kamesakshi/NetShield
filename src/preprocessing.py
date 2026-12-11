"""
preprocessing.py - loading, cleaning, labelling and encoding NSL-KDD data.

KEY IDEA (prevents data leakage and training/serving mismatch):
    All encoding / imputation / scaling lives inside an sklearn *Pipeline*.
    - During training the pipeline is fitted on the TRAINING data only.
    - The same fitted pipeline object is saved to disk and loaded by the app,
      so uploaded data is transformed in exactly the same way.
    Nothing is ever "fitted" on the test set.
"""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_COLUMNS, ATTACK_CATEGORY, CATEGORICAL_FEATURES, DIFFICULTY_COLUMN,
    FEATURE_COLUMNS, LABEL_COLUMN, NUMERIC_FEATURES, RATE_COLUMNS,
)


# ----------------------------------------------------------------------------
# 1. Loading
# ----------------------------------------------------------------------------
def _looks_like_header(first_line: str) -> bool:
    """The raw NSL-KDD files start with a number (duration). A header starts with text."""
    first_cell = first_line.split(",")[0].strip().strip('"')
    try:
        float(first_cell)
        return False
    except ValueError:
        return True


def standardise_columns(df: pd.DataFrame, has_header: bool) -> pd.DataFrame:
    """Give a raw table the official NSL-KDD column names (or validate existing ones)."""
    if has_header:
        df = df.rename(columns=lambda c: str(c).strip())
        # Some Kaggle copies call the label column 'class' or 'attack'.
        df = df.rename(columns={"class": LABEL_COLUMN, "attack": LABEL_COLUMN,
                                "attack_type": LABEL_COLUMN})
        missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(
                f"The file has a header row but is missing {len(missing)} required "
                f"column(s): {', '.join(missing[:6])}{' ...' if len(missing) > 6 else ''}."
            )
        return df.reset_index(drop=True)

    n = df.shape[1]
    if n not in (41, 42, 43):
        raise ValueError(
            f"Expected 41 (features only), 42 (+label) or 43 (+label +difficulty) columns "
            f"but the file has {n}. Is this an NSL-KDD file?"
        )
    df = df.copy()
    df.columns = ALL_COLUMNS[:n]
    return df.reset_index(drop=True)


def read_nsl_kdd(source) -> pd.DataFrame:
    """Read an NSL-KDD file from a path OR an uploaded file object (Streamlit upload).

    Raises ValueError with a readable message for empty / malformed files.
    """
    try:
        if isinstance(source, (str, Path)):
            raw = Path(source).read_bytes()
        else:
            raw = source.read()
            if hasattr(source, "seek"):
                source.seek(0)
    except FileNotFoundError:
        raise FileNotFoundError(
            f"File not found: {source}. See README -> 'Download the dataset'."
        ) from None

    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else raw
    if not text.strip():
        raise ValueError("The file is empty.")

    first_line = text.splitlines()[0]
    has_header = _looks_like_header(first_line)
    try:
        df = pd.read_csv(io.StringIO(text), header=0 if has_header else None)
    except Exception as exc:  # pandas raises several different parser errors
        raise ValueError(f"Could not parse the file as CSV: {exc}") from exc
    if df.empty:
        raise ValueError("The file contains no data rows.")
    return standardise_columns(df, has_header)


def load_nsl_kdd(path) -> pd.DataFrame:
    """Load + clean + label one NSL-KDD file (convenience wrapper)."""
    df = read_nsl_kdd(path)
    df, _ = clean_features(df)
    return add_labels(df)


# ----------------------------------------------------------------------------
# 2. Cleaning (stateless - nothing is learned from the data, so no leakage)
# ----------------------------------------------------------------------------
def clean_features(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fix invalid values and return (clean_df, report).

    Decisions (documented in the project report):
      * numeric columns: non-numeric text and +/-inf become NaN, negatives become NaN
      * rate columns must lie in [0, 1]; values outside become NaN
      * NaN in numeric columns is later filled with 0 by the pipeline's imputer
      * categorical columns: text is stripped and lower-cased; blanks -> 'unknown'
      * exact duplicate rows are only COUNTED, not removed (so record numbers
        in the file keep matching the rows shown in the app)
    """
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required feature columns: {', '.join(missing[:6])}")

    out = df.copy()
    report = {"rows": int(len(out)), "missing_values": 0, "non_numeric_values": 0,
              "negative_values": 0, "rate_out_of_range": 0, "duplicate_rows": 0}
    report["missing_values"] = int(out[FEATURE_COLUMNS].isna().sum().sum())

    for col in NUMERIC_FEATURES:
        original = out[col]
        numeric = pd.to_numeric(original, errors="coerce")
        report["non_numeric_values"] += int((numeric.isna() & original.notna()).sum())
        numeric = numeric.replace([np.inf, -np.inf], np.nan)
        neg = numeric < 0
        report["negative_values"] += int(neg.sum())
        numeric = numeric.mask(neg)
        if col in RATE_COLUMNS:
            bad = numeric > 1
            report["rate_out_of_range"] += int(bad.sum())
            numeric = numeric.mask(bad)
        out[col] = numeric.astype("float64")

    for col in CATEGORICAL_FEATURES:
        cleaned = out[col].astype("string").str.strip().str.lower()
        out[col] = cleaned.fillna("unknown").replace("", "unknown").astype(object)

    report["duplicate_rows"] = int(out.duplicated(subset=FEATURE_COLUMNS).sum())
    return out, report


# ----------------------------------------------------------------------------
# 3. Labels
# ----------------------------------------------------------------------------
def add_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Add `attack_category` (Normal/DoS/Probe/R2L/U2R) and `binary_label` (0/1).

    If the file has no label column (pure unlabeled traffic) nothing is added.
    The ORIGINAL attack name stays in the `label` column.
    """
    out = df.copy()
    if LABEL_COLUMN not in out.columns:
        return out
    name = out[LABEL_COLUMN].astype("string").str.strip().str.lower().str.rstrip(".")
    out[LABEL_COLUMN] = name.astype(object)
    out["attack_category"] = name.map(ATTACK_CATEGORY).fillna("Unknown").astype(object)
    # Anything that is not literally 'normal' is treated as an attack (incl. unknown names).
    out["binary_label"] = (name != "normal").astype(int)
    return out


def has_labels(df: pd.DataFrame) -> bool:
    return "binary_label" in df.columns and "attack_category" in df.columns


def class_distribution(df: pd.DataFrame) -> dict:
    """REAL counts computed from the data (never hard-coded)."""
    if not has_labels(df):
        return {}
    cats = df["attack_category"].value_counts().to_dict()
    return {
        "total": int(len(df)),
        "normal": int((df["binary_label"] == 0).sum()),
        "attack": int((df["binary_label"] == 1).sum()),
        "by_category": {k: int(cats.get(k, 0)) for k in
                        ["Normal", "DoS", "Probe", "R2L", "U2R", "Unknown"] if cats.get(k, 0)},
    }


# ----------------------------------------------------------------------------
# 4. The encoding pipeline (fitted on TRAIN data only)
# ----------------------------------------------------------------------------
def build_pipeline(model, scale: bool = False) -> Pipeline:
    """preprocessing + model in ONE object.

    numeric     -> fill missing with 0 (+ StandardScaler for Logistic Regression)
    categorical -> one-hot encoding (protocol_type, service, flag);
                   categories never seen in training are ignored safely.
    """
    numeric_steps = [("impute", SimpleImputer(strategy="constant", fill_value=0.0))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    preprocess = ColumnTransformer(
        [
            ("num", Pipeline(numeric_steps), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def prepare_features(df: pd.DataFrame) -> pd.DataFrame:
    """Validate + clean + select the 41 model inputs, in the right order.

    Used by BOTH training and the live app, so they can never disagree.
    """
    if df is None or len(df) == 0:
        raise ValueError("No records to analyse.")
    cleaned, _ = clean_features(df)
    return cleaned[FEATURE_COLUMNS]


def preprocessing_summary(df: pd.DataFrame) -> dict:
    """Information shown on the Traffic Analysis page."""
    _, report = clean_features(df)
    report["feature_columns"] = len(FEATURE_COLUMNS)
    report["has_label"] = LABEL_COLUMN in df.columns
    report["has_difficulty"] = DIFFICULTY_COLUMN in df.columns
    return report
