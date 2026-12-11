"""Tests: model training, prediction, risk logic, metrics and database storage."""
import sqlite3

import numpy as np
import pandas as pd
import pytest

from src.database import (
    clear_history, delete_run, get_run_records, list_runs, run_overview, run_summary,
    save_run, search_history,
)
from src.evaluation import category_detection, compute_metrics
from src.prediction import ModelNotFoundError, analyse, classify_risk, load_model, predict_ml
from src.preprocessing import prepare_features
from tests.conftest import make_record


# ---- training / prediction --------------------------------------------------------------------
def test_training_produces_a_working_pipeline(small_bundle, sample_df):
    pred = small_bundle["pipeline"].predict(prepare_features(sample_df))
    assert set(np.unique(pred)) <= {0, 1}
    assert len(pred) == len(sample_df)


def test_predict_ml_output_format(small_bundle, sample_df):
    out = predict_ml(small_bundle, sample_df.head(20))
    assert list(out.columns) == ["ml_result", "ml_score"]
    assert out["ml_score"].between(0, 1).all()
    assert set(out["ml_result"]) <= {"Normal", "Attack"}


def test_analyse_combines_both_detectors(small_bundle, sample_df):
    res = analyse(sample_df.head(50), small_bundle)
    expected = {"record_id", "rule_result", "triggered_rules", "ml_result", "ml_score", "final_result", "risk"}
    assert expected <= set(res.columns) and len(res) == 50
    either = res["rule_result"].eq("Attack") | res["ml_result"].eq("Attack")
    assert (res["final_result"].eq("Attack") == either).all()


def test_analyse_flags_synthetic_attack_and_passes_synthetic_normal(small_bundle):
    df = pd.DataFrame([make_record(), make_record(flag="S0", serror_rate=1.0, count=300, srv_count=300)])
    res = analyse(df, small_bundle)
    assert res.loc[0, "rule_result"] == "Normal" and res.loc[1, "rule_result"] == "Attack"


def test_analyse_rejects_bad_input(small_bundle):
    with pytest.raises(ValueError):
        analyse(pd.DataFrame(), small_bundle)
    with pytest.raises(ValueError):
        analyse(pd.DataFrame([{"duration": 1}]), small_bundle)


def test_missing_model_gives_clear_error(tmp_path):
    with pytest.raises(ModelNotFoundError):
        load_model(tmp_path / "nope.pkl")


def test_saved_model_works_on_real_sample(real_bundle, sample_df):
    """Uses the model trained by src/train_model.py (skipped if not trained yet)."""
    out = predict_ml(real_bundle, sample_df)
    acc = (out["ml_result"].eq("Attack").astype(int) == sample_df["binary_label"]).mean()
    assert acc > 0.6  # loose sanity bound; exact numbers live in reports/evaluation_results.json
    normal = sample_df[sample_df["binary_label"] == 0]
    attack = sample_df[sample_df["binary_label"] == 1]
    assert predict_ml(real_bundle, attack)["ml_score"].mean() > predict_ml(real_bundle, normal)["ml_score"].mean()


# ---- risk -----------------------------------------------------------------------------------------
@pytest.mark.parametrize("rule, ml, score, expected", [
    (True, True, 0.95, "High Risk"), (True, True, 0.60, "Medium Risk"),
    (True, False, 0.10, "Medium Risk"), (False, True, 0.90, "Medium Risk"),
    (False, False, 0.05, "Low Risk")])
def test_risk_table(rule, ml, score, expected):
    assert classify_risk(rule, ml, score) == expected


# ---- metrics -----------------------------------------------------------------------------------------
def test_metrics_match_hand_calculation():
    y_true = [0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
    y_pred = [0, 0, 0, 1, 1, 1, 1, 1, 0, 0]       # TN=3 FP=1 TP=4 FN=2
    m = compute_metrics(y_true, y_pred)
    assert m["confusion_matrix"] == [[3, 1], [2, 4]]
    assert m["accuracy"] == pytest.approx(0.7)
    assert m["precision"] == pytest.approx(4 / 5)
    assert m["recall"] == m["detection_rate"] == pytest.approx(4 / 6)
    assert m["false_positive_rate"] == pytest.approx(1 / 4)
    assert m["false_negative_rate"] == pytest.approx(2 / 6)
    assert m["roc_auc"] is None  # no score given


def test_metrics_with_score_and_length_check():
    m = compute_metrics([0, 0, 1, 1], [0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9])
    assert m["roc_auc"] == 1.0
    with pytest.raises(ValueError):
        compute_metrics([0, 1], [0])


def test_category_detection():
    out = category_detection(["Normal", "DoS", "DoS", "Probe"], [0, 1, 0, 1])
    assert out["DoS"]["rate"] == 0.5 and out["Probe"]["rate"] == 1.0 and "Normal" not in out


# ---- database -----------------------------------------------------------------------------------------
def _results(small_bundle, sample_df, n=40):
    return analyse(sample_df.head(n), small_bundle)


def test_database_roundtrip(small_bundle, sample_df, temp_db):
    res = _results(small_bundle, sample_df)
    run_id = save_run(res, "sample.csv", true_category=sample_df["attack_category"].head(40), db_path=temp_db)
    runs = list_runs(db_path=temp_db)
    assert runs.loc[0, "n_records"] == 40 and runs.loc[0, "source_name"] == "sample.csv"
    stored = get_run_records(run_id, db_path=temp_db)
    assert len(stored) == 40
    assert stored["final_result"].tolist() == res["final_result"].tolist()
    summary = run_summary(run_id, db_path=temp_db)
    assert summary["total"] == 40 and summary["normal"] + summary["attack"] == 40
    assert run_overview(db_path=temp_db).loc[0, "attacks"] == summary["attack"]


def test_database_filters_delete_and_clear(small_bundle, sample_df, temp_db):
    res = _results(small_bundle, sample_df)
    r1 = save_run(res, "a.csv", db_path=temp_db)
    save_run(res, "b.csv", db_path=temp_db)
    attacks_only = search_history(run_id=r1, final_result="Attack", db_path=temp_db)
    assert (attacks_only["final_result"] == "Attack").all()
    delete_run(r1, db_path=temp_db)
    assert len(list_runs(db_path=temp_db)) == 1
    assert search_history(run_id=r1, db_path=temp_db).empty  # cascade delete
    clear_history(db_path=temp_db)
    assert list_runs(db_path=temp_db).empty


def test_database_rejects_bad_input_and_is_injection_safe(small_bundle, sample_df, temp_db):
    with pytest.raises(ValueError):
        save_run(pd.DataFrame({"x": [1]}), "bad", db_path=temp_db)
    with pytest.raises(ValueError):
        save_run(_results(small_bundle, sample_df).iloc[0:0], "empty", db_path=temp_db)
    res = _results(small_bundle, sample_df, 5)
    save_run(res, "x'); DROP TABLE scans;--", db_path=temp_db)   # hostile text is stored as plain text
    assert len(search_history(db_path=temp_db, risk="x' OR '1'='1")) == 0
    with sqlite3.connect(temp_db) as conn:
        assert conn.execute("SELECT COUNT(*) FROM scans").fetchone()[0] == 5


def test_tests_never_use_the_real_database():
    from src.config import DB_PATH, DATA_DIR
    assert DB_PATH.parent != DATA_DIR
