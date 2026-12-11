"""Shared pytest fixtures. Runs automatically before the tests."""
import os
import sys
import tempfile
from pathlib import Path

# The tests must NEVER touch your real scan history -> use a throw-away database.
_TMP = Path(tempfile.mkdtemp(prefix="netshield_test_"))
os.environ["NETSHIELD_DB"] = str(_TMP / "test_history.db")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import pytest  # noqa: E402
from sklearn.ensemble import RandomForestClassifier  # noqa: E402

from src.config import FEATURE_COLUMNS, MODEL_PATH, SAMPLE_FILE  # noqa: E402
from src.preprocessing import build_pipeline, load_nsl_kdd, prepare_features  # noqa: E402


def make_record(**overrides) -> dict:
    """One synthetic, harmless 'normal-looking' connection; override fields to make attacks."""
    base = {c: 0 for c in FEATURE_COLUMNS}
    base.update({"protocol_type": "tcp", "service": "http", "flag": "SF", "src_bytes": 230,
                 "dst_bytes": 5000, "logged_in": 1, "count": 3, "srv_count": 3,
                 "same_srv_rate": 1.0, "dst_host_count": 20, "dst_host_srv_count": 20,
                 "dst_host_same_srv_rate": 1.0})
    base.update(overrides)
    return base


@pytest.fixture(scope="session")
def sample_df():
    """300 real KDDTest+ records (labelled) that ship with the project."""
    return load_nsl_kdd(SAMPLE_FILE)


@pytest.fixture(scope="session")
def small_bundle(sample_df):
    """A tiny Random Forest trained on the sample file - fast, for code-path tests."""
    pipe = build_pipeline(RandomForestClassifier(n_estimators=30, random_state=0, n_jobs=1))
    pipe.fit(prepare_features(sample_df), sample_df["binary_label"])
    return {"pipeline": pipe, "metadata": {}}


@pytest.fixture(scope="session")
def real_bundle():
    """The model produced by `python -m src.train_model` (skips if not trained yet)."""
    if not MODEL_PATH.exists():
        pytest.skip("models/intrusion_model.pkl not found - run: python -m src.train_model")
    from src.prediction import load_model
    return load_model(MODEL_PATH)


@pytest.fixture()
def temp_db(tmp_path):
    return tmp_path / "unit_test.db"
