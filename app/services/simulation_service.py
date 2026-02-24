
from sqlalchemy.orm import Session
from sqlalchemy import func, extract
from statsmodels.tsa.arima.model import ARIMA
import pandas as pd
import numpy as np
import logging

from app.models.transaction import Transaction

logger = logging.getLogger(__name__)

def get_monthly_net_cash(db: Session, business_id: int):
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
        income = float(row.income or 0)
        expense = float(row.expense or 0)
        data.append(income - expense)

    return data

def monte_carlo_simulation(
    db: Session,
    business_id: int,
    periods: int = 6,
    simulations: int = 1000
):
    series_data = get_monthly_net_cash(db, business_id)

    if len(series_data) < 3:
        return {"error": "Insufficient data. At least 3 months of history required for simulation."}

    try:
        series = pd.Series(series_data)
        
        # Fit ARIMA
        model = ARIMA(series, order=(1, 1, 1))
        model_fit = model.fit()

        baseline_forecast = model_fit.forecast(steps=periods)
        residuals = model_fit.resid

        simulated_paths = []

        for _ in range(simulations):
            path = []
            for step in range(periods):
                shock = np.random.choice(residuals)
                forecast_value = baseline_forecast.iloc[step] + shock
                path.append(float(forecast_value))
            simulated_paths.append(path)

        simulated_paths = np.array(simulated_paths)
        
        # We return the final outcomes for the histogram
        final_outcomes = simulated_paths[:, -1].tolist()

        # Risk Metrics
        var_95 = np.percentile(final_outcomes, 5)
        expected_final = np.mean(final_outcomes)
        prob_negative = float((np.array(final_outcomes) < 0).sum() / simulations)

        return {
            "simulation_periods": periods,
            "simulations_run": simulations,
            "simulations": final_outcomes, # The raw data for the chart
            "expected_final_cash": round(float(expected_final), 2),
            "value_at_risk_95_final": round(float(var_95), 2),
            "probability_negative_cash": round(prob_negative, 4),
            "worst_case_scenario": round(float(np.min(final_outcomes)), 2)
        }
    except Exception as e:
        logger.error(f"Simulation Error: {e}")
        return {"error": "Simulated engine failed to converge on the current data pattern."}
