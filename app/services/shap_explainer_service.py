import joblib
import shap
import numpy as np
from pathlib import Path

from app.services.feature_engineering_service import compute_features

MODEL_PATH = Path(__file__).resolve().parents[2] / "ml" / "model.joblib"

model = joblib.load(MODEL_PATH)
explainer = shap.TreeExplainer(model)

FEATURE_ORDER = [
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

RISK_LABELS = {
    0: "Low Risk",
    1: "Medium Risk",
    2: "High Risk"
}


def explain_risk(db, business_id: int):

    features = compute_features(db, business_id)

    if features is None:
        return {"error": "Not enough data for explanation"}

    X = np.array([[features[f] for f in FEATURE_ORDER]])

    prediction = model.predict(X)[0]
    probabilities = model.predict_proba(X)[0]

    shap_values = explainer.shap_values(X)
    
    # Handle different SHAP output formats (list vs 3D array vs Explanation object)
    if isinstance(shap_values, list):
        shap_for_class = shap_values[prediction][0]
    elif isinstance(shap_values, np.ndarray) and len(shap_values.shape) == 3:
        shap_for_class = shap_values[0, :, prediction]
    elif hasattr(shap_values, "values"): # Explanation object
        shap_for_class = shap_values.values[0, :, prediction]
    else:
        shap_for_class = shap_values[0]

    contributions = list(zip(FEATURE_ORDER, shap_for_class))
    contributions.sort(key=lambda x: abs(x[1]), reverse=True)

    explanation = []

    for feature, value in contributions[:5]:
        explanation.append({
            "feature": feature,
            "impact": round(float(value), 5),
            "effect": "increases risk" if value > 0 else "reduces risk"
        })

    return {
        "predicted_risk_level": RISK_LABELS[prediction],
        "probability_distribution": {
            "low": round(float(probabilities[0]), 4),
            "medium": round(float(probabilities[1]), 4),
            "high": round(float(probabilities[2]), 4)
        },
        "top_explanations": explanation,
        "note": "SHAP values represent feature contribution toward predicted risk class"
    }