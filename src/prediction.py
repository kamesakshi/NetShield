"""
prediction.py - run BOTH detectors on records and assign a risk category.

The app and the training script both go through `prepare_features`
(src/preprocessing.py) and the saved sklearn Pipeline, so the live app uses
exactly the same preprocessing as training.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import MODEL_PATH
from src.preprocessing import prepare_features
from src.rule_engine import RuleEngine

HIGH_CONFIDENCE = 0.80  # ML score at/above which a flag is considered "strong"


class ModelNotFoundError(FileNotFoundError):
    """Raised when models/intrusion_model.pkl does not exist yet."""


def load_model(path: str | Path = MODEL_PATH) -> dict:
    """Load the saved bundle: {'pipeline', 'metadata'}."""
    path = Path(path)
    if not path.exists():
        raise ModelNotFoundError(
            f"Trained model not found at {path}. Run:  python -m src.train_model"
        )
    bundle = joblib.load(path)
    if not isinstance(bundle, dict) or "pipeline" not in bundle:
        raise ValueError("The model file is not a valid NetShield model bundle.")
    return bundle


def predict_ml(bundle: dict, df: pd.DataFrame) -> pd.DataFrame:
    """Random Forest prediction. ml_score = model's score for the 'Attack' class (0..1)."""
    features = prepare_features(df)
    pipeline = bundle["pipeline"]
    proba = pipeline.predict_proba(features)
    attack_col = list(pipeline.classes_).index(1)
    score = proba[:, attack_col]
    return pd.DataFrame({
        "ml_result": np.where(score >= 0.5, "Attack", "Normal"),
        "ml_score": score,
    })


def classify_risk(rule_attack: bool, ml_attack: bool, ml_score: float) -> str:
    """Transparent risk table (also shown in the app and README):

        High   : BOTH detectors say Attack AND the ML score >= 0.80
        Medium : at least one detector says Attack (but not the High case)
        Low    : neither detector raised an alarm

    The ML score is the model's confidence for this record - NOT the real-world
    probability that an attack is happening.
    """
    if rule_attack and ml_attack and ml_score >= HIGH_CONFIDENCE:
        return "High Risk"
    if rule_attack or ml_attack:
        return "Medium Risk"
    return "Low Risk"


def analyse(df: pd.DataFrame, bundle: dict, rule_engine: RuleEngine | None = None) -> pd.DataFrame:
    """Run rules + Random Forest on every record and combine the verdicts.

    final_result policy ("defence in depth"): Attack if EITHER detector flags it.
    The risk category then tells the analyst how much the two methods agree.
    """
    engine = rule_engine or RuleEngine()
    df = df.reset_index(drop=True)
    rules = engine.detect(prepare_features(df))
    ml = predict_ml(bundle, df)

    result = pd.DataFrame({"record_id": np.arange(len(df))})
    result = pd.concat([result, rules, ml], axis=1)
    rule_flag = result["rule_result"].eq("Attack").to_numpy()
    ml_flag = result["ml_result"].eq("Attack").to_numpy()
    result["final_result"] = np.where(rule_flag | ml_flag, "Attack", "Normal")
    result["risk"] = [classify_risk(r, m, s) for r, m, s in
                      zip(rule_flag, ml_flag, result["ml_score"].to_numpy())]
    return result
