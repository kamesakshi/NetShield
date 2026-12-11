"""Tests: dataset loading, cleaning, labelling, encoding, invalid input."""
import io

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier

from src.config import ATTACK_CATEGORY, FEATURE_COLUMNS, TEST_FILE, TRAIN_FILE
from src.preprocessing import (
    add_labels, build_pipeline, class_distribution, clean_features, load_nsl_kdd,
    prepare_features, read_nsl_kdd,
)
from tests.conftest import make_record


# ---- loading ---------------------------------------------------------------------------------
def test_sample_file_loads_with_labels(sample_df):
    assert len(sample_df) == 300
    assert {"label", "attack_category", "binary_label"} <= set(sample_df.columns)
    assert set(sample_df["attack_category"]) <= {"Normal", "DoS", "Probe", "R2L", "U2R"}


@pytest.mark.skipif(not (TRAIN_FILE.exists() and TEST_FILE.exists()), reason="NSL-KDD files not in data/")
def test_full_dataset_shapes_and_no_missing():
    train, test = load_nsl_kdd(TRAIN_FILE), load_nsl_kdd(TEST_FILE)
    assert train.shape[0] == 125973 and test.shape[0] == 22544  # official NSL-KDD sizes
    assert train[FEATURE_COLUMNS].isna().sum().sum() == 0
    assert class_distribution(train)["normal"] + class_distribution(train)["attack"] == len(train)
    assert "Unknown" not in set(train["attack_category"]) | set(test["attack_category"])  # every attack name is mapped


def test_headerless_43_42_41_columns():
    row = ",".join(str(v) for v in make_record().values())
    for extra, n_cols in [(",normal,20", 43), (",normal", 42), ("", 41)]:
        df = read_nsl_kdd(io.StringIO(row + extra + "\n"))
        assert df.shape == (1, n_cols)


def test_header_file_is_detected():
    df = pd.DataFrame([make_record()])
    df["label"] = "normal"
    loaded = read_nsl_kdd(io.StringIO(df.to_csv(index=False)))
    assert list(loaded.columns[:3]) == ["duration", "protocol_type", "service"]


@pytest.mark.parametrize("bad", ["", "   \n", "1,2,3\n4,5,6\n", "a,b,c\n1,2,3\n"])
def test_invalid_files_raise_clear_errors(bad):
    with pytest.raises(ValueError):
        read_nsl_kdd(io.StringIO(bad))


def test_missing_file_message():
    with pytest.raises(FileNotFoundError):
        read_nsl_kdd("does_not_exist.txt")


# ---- cleaning --------------------------------------------------------------------------------
def test_clean_features_handles_invalid_values():
    df = pd.DataFrame([make_record(src_bytes="abc", serror_rate=7.5, duration=-4,
                                   dst_bytes=np.inf, service="  HTTP ")])
    clean, report = clean_features(df)
    assert clean.loc[0, ["src_bytes", "serror_rate", "duration", "dst_bytes"]].isna().all()
    assert clean.loc[0, "service"] == "http"
    assert report["non_numeric_values"] == 1 and report["rate_out_of_range"] == 1
    assert report["negative_values"] == 1


def test_prepare_features_rejects_empty_and_missing_columns():
    with pytest.raises(ValueError):
        prepare_features(pd.DataFrame())
    with pytest.raises(ValueError):
        prepare_features(pd.DataFrame([{"duration": 1}]))


# ---- labels ----------------------------------------------------------------------------------
def test_label_mapping_and_binary_target():
    df = pd.DataFrame([make_record() for _ in range(5)])
    df["label"] = ["normal", "neptune", "satan", "guess_passwd", "buffer_overflow"]
    out = add_labels(df)
    assert out["attack_category"].tolist() == ["Normal", "DoS", "Probe", "R2L", "U2R"]
    assert out["binary_label"].tolist() == [0, 1, 1, 1, 1]
    assert out["label"].tolist() == df["label"].tolist()  # original attack names are preserved


def test_unknown_attack_name_is_marked_unknown_but_binary_attack():
    df = pd.DataFrame([make_record()])
    df["label"] = "brand_new_attack"
    out = add_labels(df)
    assert out.loc[0, "attack_category"] == "Unknown" and out.loc[0, "binary_label"] == 1


def test_all_four_attack_categories_exist_in_mapping():
    assert {"DoS", "Probe", "R2L", "U2R"} <= set(ATTACK_CATEGORY.values())


# ---- encoding / leakage ----------------------------------------------------------------------
def test_encoder_is_fitted_on_training_data_only_and_tolerates_unseen_categories(sample_df):
    train = sample_df.iloc[:150]
    pipe = build_pipeline(RandomForestClassifier(n_estimators=5, random_state=0))
    pipe.fit(prepare_features(train), train["binary_label"])
    learned = set(pipe.named_steps["preprocess"].named_transformers_["cat"].categories_[1])
    assert learned == set(train["service"])            # nothing from the other rows leaked in
    unseen = pd.DataFrame([make_record(service="totally_new_service")])
    assert pipe.predict(prepare_features(unseen)).shape == (1,)   # no crash on unseen category


def test_train_and_test_files_are_separate_sources():
    if not (TRAIN_FILE.exists() and TEST_FILE.exists()):
        pytest.skip("dataset not present")
    assert TRAIN_FILE != TEST_FILE
