import joblib
import numpy as np
from pathlib import Path

from app.services.feature_engineering_service import compute_features


MODEL_PATH = Path(__file__).resolve().parents[2] / "ml" / "model.joblib"

model = joblib.load(MODEL_PATH)


def classify_risk(db, business_id: int):

    features = compute_features(db, business_id)

    if features is None:
        return {"error": "Not enough data for risk analysis"}

    feature_order = [
        "income_volatility",
        "expense_volatility",
        "net_cash_volatility",
        "net_cash_slope",
        "expense_slope",
        "expense_acceleration",
        "burn_rate",
        "income_expense_ratio",
        "monte_carlo_var_95",
        "monte_carlo_prob_negative",
        "forecast_variance"
    ]

    X = np.array([[features[f] for f in feature_order]])

    probabilities = model.predict_proba(X)[0]
    prediction = model.predict(X)[0]

    risk_levels = {
        0: "Low Risk",
        1: "Medium Risk",
        2: "High Risk"
    }

    # Feature importance
    importances = model.feature_importances_
    feature_importance = dict(
        sorted(
            zip(feature_order, importances),
            key=lambda x: x[1],
            reverse=True
        )
    )

    return {
        "risk_level": risk_levels[prediction],
        "risk_probability_distribution": {
            "low": round(float(probabilities[0]), 4),
            "medium": round(float(probabilities[1]), 4),
            "high": round(float(probabilities[2]), 4)
        },
        "top_risk_drivers": list(feature_importance.keys())[:3],
        "engineered_features": features
    }