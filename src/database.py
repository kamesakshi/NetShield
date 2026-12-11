"""
database.py - SQLite storage for scan history.

Two tables:
    runs  : one row per analysis ("scan") - when, which file, how many records
    scans : one row per analysed record - verdicts, triggered rules, risk

Only analysis results are stored (record number, verdicts, rule names, risk and
- if the uploaded file had one - the dataset's own attack category). No raw
traffic features, no IP addresses (NSL-KDD has none).

All SQL uses '?' placeholders (parameterised queries), which prevents SQL injection.
"""
from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.config import DB_PATH

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    analysed_at  TEXT NOT NULL,
    source_name  TEXT NOT NULL,
    n_records    INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS scans (
    scan_id         INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER NOT NULL REFERENCES runs(run_id) ON DELETE CASCADE,
    analysed_at     TEXT NOT NULL,
    record_id       INTEGER NOT NULL,
    true_category   TEXT,
    final_result    TEXT NOT NULL,
    rule_result     TEXT NOT NULL,
    ml_result       TEXT NOT NULL,
    ml_score        REAL,
    triggered_rules TEXT,
    risk            TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_scans_run ON scans(run_id);
"""

REQUIRED_COLUMNS = ["record_id", "final_result", "rule_result", "ml_result", "risk"]


def _connect(db_path) -> sqlite3.Connection:
    Path(db_path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db(db_path=DB_PATH) -> None:
    with closing(_connect(db_path)) as conn:
        conn.executescript(SCHEMA)
        conn.commit()


def save_run(results: pd.DataFrame, source_name: str, true_category=None,
             db_path=DB_PATH) -> int:
    """Store one analysis. Returns the new run_id.

    results       : DataFrame produced by prediction.analyse()
    true_category : optional list/Series (same length) with the dataset's own category
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in results.columns]
    if missing:
        raise ValueError(f"Results are missing required columns: {missing}")
    if len(results) == 0:
        raise ValueError("Nothing to save: results are empty.")
    if true_category is not None and len(true_category) != len(results):
        raise ValueError("true_category must have the same length as results.")

    init_db(db_path)
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cats = list(true_category) if true_category is not None else [None] * len(results)
    scores = results["ml_score"].tolist() if "ml_score" in results else [None] * len(results)
    rules = results["triggered_rules"].tolist() if "triggered_rules" in results else [""] * len(results)

    rows = [
        (None, now, int(r), c, f, ru, ml, s, tr, rk)
        for r, c, f, ru, ml, s, tr, rk in zip(
            results["record_id"], cats, results["final_result"], results["rule_result"],
            results["ml_result"], scores, rules, results["risk"])
    ]
    with closing(_connect(db_path)) as conn:
        cur = conn.execute(
            "INSERT INTO runs (analysed_at, source_name, n_records) VALUES (?, ?, ?)",
            (now, str(source_name), len(results)))
        run_id = cur.lastrowid
        conn.executemany(
            "INSERT INTO scans (run_id, analysed_at, record_id, true_category, final_result, "
            "rule_result, ml_result, ml_score, triggered_rules, risk) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [(run_id,) + row[1:] for row in rows])
        conn.commit()
    return int(run_id)


def list_runs(limit: int = 50, db_path=DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        return pd.read_sql_query(
            "SELECT run_id, analysed_at, source_name, n_records FROM runs "
            "ORDER BY run_id DESC LIMIT ?", conn, params=(int(limit),))


def run_overview(limit: int = 50, db_path=DB_PATH) -> pd.DataFrame:
    """Runs plus attack / high-risk counts (for the dashboard and history charts)."""
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        df = pd.read_sql_query(
            "SELECT r.run_id, r.analysed_at, r.source_name, r.n_records, "
            "COALESCE(SUM(s.final_result = 'Attack'), 0) AS attacks, "
            "COALESCE(SUM(s.risk = 'High Risk'), 0) AS high_risk "
            "FROM runs r LEFT JOIN scans s ON s.run_id = r.run_id "
            "GROUP BY r.run_id ORDER BY r.run_id DESC LIMIT ?", conn, params=(int(limit),))
    # Force numeric types (an empty table can come back as 'object' columns on some pandas versions)
    for col in ("n_records", "attacks", "high_risk"):
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0).astype(int)
    df["attack_pct"] = (df["attacks"] / df["n_records"].where(df["n_records"] > 0, 1) * 100).round(2)
    return df


def get_run_records(run_id: int, db_path=DB_PATH) -> pd.DataFrame:
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        return pd.read_sql_query(
            "SELECT record_id, analysed_at, true_category, final_result, rule_result, ml_result, "
            "ml_score, triggered_rules, risk FROM scans WHERE run_id = ? ORDER BY record_id",
            conn, params=(int(run_id),))


def search_history(run_id: int | None = None, final_result: str | None = None,
                   risk: str | None = None, limit: int = 1000, db_path=DB_PATH) -> pd.DataFrame:
    """Filtered view for the Scan History page (filters are optional)."""
    init_db(db_path)
    sql = ("SELECT s.run_id, s.analysed_at, s.record_id, s.final_result, s.rule_result, "
           "s.ml_result, s.ml_score, s.triggered_rules, s.risk FROM scans s WHERE 1=1")
    params: list = []
    if run_id is not None:
        sql += " AND s.run_id = ?"
        params.append(int(run_id))
    if final_result:
        sql += " AND s.final_result = ?"
        params.append(final_result)
    if risk:
        sql += " AND s.risk = ?"
        params.append(risk)
    sql += " ORDER BY s.scan_id DESC LIMIT ?"
    params.append(int(limit))
    with closing(_connect(db_path)) as conn:
        return pd.read_sql_query(sql, conn, params=params)


def run_summary(run_id: int, db_path=DB_PATH) -> dict:
    """Counts for one run (used by the dashboard KPIs)."""
    df = get_run_records(run_id, db_path)
    if df.empty:
        return {}
    return {
        "total": int(len(df)),
        "normal": int((df["final_result"] == "Normal").sum()),
        "attack": int((df["final_result"] == "Attack").sum()),
        "rule_attack": int((df["rule_result"] == "Attack").sum()),
        "ml_attack": int((df["ml_result"] == "Attack").sum()),
        "both": int(((df["rule_result"] == "Attack") & (df["ml_result"] == "Attack")).sum()),
        "risk": df["risk"].value_counts().to_dict(),
    }


def delete_run(run_id: int, db_path=DB_PATH) -> None:
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        conn.execute("DELETE FROM runs WHERE run_id = ?", (int(run_id),))
        conn.commit()


def clear_history(db_path=DB_PATH) -> None:
    init_db(db_path)
    with closing(_connect(db_path)) as conn:
        conn.execute("DELETE FROM scans")
        conn.execute("DELETE FROM runs")
        conn.commit()
