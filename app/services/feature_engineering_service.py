from sqlalchemy.orm import Session
from sqlalchemy import func, extract
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from app.models.transaction import Transaction
from app.services.simulation_service import monte_carlo_simulation


def get_monthly_dataframe(db: Session, business_id: int):
    results = db.query(
        extract("year", Transaction.date).label("year"),
        extract("month", Transaction.date).label("month"),
        func.sum(Transaction.income).label("income"),
        func.sum(Transaction.expense).label("expense")
    ).filter(
        Transaction.business_id == business_id
    ).group_by(
        extract("year", Transaction.date),
        extract("month", Transaction.date)
    ).order_by(
        extract("year", Transaction.date),
        extract("month", Transaction.date)
    ).all()

    data = []

    for row in results:
        income = row.income or 0
        expense = row.expense or 0
        net = income - expense

        data.append({
            "income": income,
            "expense": expense,
            "net_cash": net
        })

    df = pd.DataFrame(data)

    if df.empty or len(df) < 4:
        return None

    return df


def compute_slope(values):
    X = np.arange(len(values)).reshape(-1, 1)
    y = np.array(values)
    model = LinearRegression()
    model.fit(X, y)
    return model.coef_[0]


def compute_features(db: Session, business_id: int):
    df = get_monthly_dataframe(db, business_id)

    if df is None:
        return None

    # Basic volatility
    income_volatility = df["income"].std()
    expense_volatility = df["expense"].std()
    net_cash_volatility = df["net_cash"].std()

    # Trend (slope)
    net_cash_slope = compute_slope(df["net_cash"])
    expense_slope = compute_slope(df["expense"])

    # Expense acceleration (second derivative approx)
    expense_acceleration = np.gradient(np.gradient(df["expense"])).mean()

    # Burn rate (average negative months)
    negative_months = df[df["net_cash"] < 0]
    burn_rate = abs(negative_months["net_cash"].mean()) if not negative_months.empty else 0

    # Income/Expense ratio
    income_expense_ratio = (df["income"].mean() + 1) / (df["expense"].mean() + 1)

    # Monte Carlo Risk Metrics
    simulation_result = monte_carlo_simulation(db, business_id, periods=6, simulations=500)

    if "error" in simulation_result:
        return None

    var_95 = simulation_result["value_at_risk_95_final"]
    prob_negative = simulation_result["probability_negative_cash"]

    # Forecast variance proxy (volatility scaled)
    forecast_variance = net_cash_volatility * 1.5

    features = {
        "income_volatility": float(income_volatility),
        "expense_volatility": float(expense_volatility),
        "net_cash_volatility": float(net_cash_volatility),
        "net_cash_slope": float(net_cash_slope),
        "expense_slope": float(expense_slope),
        "expense_acceleration": float(expense_acceleration),
        "burn_rate": float(burn_rate),
        "income_expense_ratio": float(income_expense_ratio),
        "monte_carlo_var_95": float(var_95),
        "monte_carlo_prob_negative": float(prob_negative),
        "forecast_variance": float(forecast_variance)
    }

    return features