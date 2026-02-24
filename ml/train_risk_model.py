import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score


# ----------------------------
# 1. Generate Synthetic Data
# ----------------------------

def generate_synthetic_dataset(n_samples=3000):
    np.random.seed(42)

    data = []

    for _ in range(n_samples):

        income_volatility = np.random.uniform(1000, 20000)
        expense_volatility = np.random.uniform(1000, 25000)
        net_cash_volatility = np.random.uniform(1000, 30000)

        net_cash_slope = np.random.uniform(-20000, 20000)
        expense_slope = np.random.uniform(-10000, 20000)

        expense_acceleration = np.random.uniform(-5000, 5000)

        burn_rate = np.random.uniform(0, 50000)
        income_expense_ratio = np.random.uniform(0.2, 3.0)

        monte_carlo_var_95 = np.random.uniform(-50000, 80000)
        monte_carlo_prob_negative = np.random.uniform(0, 1)

        forecast_variance = np.random.uniform(1000, 40000)

        # Risk labeling logic (structured, not random)
        risk_score = 0

        if net_cash_slope < 0:
            risk_score += 2

        if monte_carlo_prob_negative > 0.4:
            risk_score += 2

        if income_expense_ratio < 1:
            risk_score += 2

        if expense_acceleration > 2000:
            risk_score += 1

        if burn_rate > 20000:
            risk_score += 1

        if monte_carlo_var_95 < 0:
            risk_score += 1

        if risk_score >= 5:
            label = 2  # High Risk
        elif risk_score >= 3:
            label = 1  # Medium Risk
        else:
            label = 0  # Low Risk

        data.append([
            income_volatility,
            expense_volatility,
            net_cash_volatility,
            net_cash_slope,
            expense_slope,
            expense_acceleration,
            burn_rate,
            income_expense_ratio,
            monte_carlo_var_95,
            monte_carlo_prob_negative,
            forecast_variance,
            label
        ])

    columns = [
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
        "forecast_variance",
        "label"
    ]

    df = pd.DataFrame(data, columns=columns)
    return df


# ----------------------------
# 2. Train Model
# ----------------------------

def train_model():

    df = generate_synthetic_dataset()

    X = df.drop("label", axis=1)
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=8,
        random_state=42
    )

    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    print("\nClassification Report:\n")
    print(classification_report(y_test, y_pred))

    roc = roc_auc_score(y_test, model.predict_proba(X_test), multi_class="ovr")
    print(f"\nROC-AUC Score: {roc:.4f}")

    joblib.dump(model, "model.joblib")
    print("\nModel saved as model.joblib")


if __name__ == "__main__":
    train_model()