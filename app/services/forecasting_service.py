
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
        net = income - expense

        data.append({
            "ds": f"{int(row.year)}-{int(row.month):02d}-01",
            "y": net
        })

    return data

def forecast_cashflow(db: Session, business_id: int, periods: int = 3):
    historical_data = get_monthly_net_cash(db, business_id)

    if len(historical_data) < 2:
        return {"error": "Insufficient data. At least 2 months of history required."}

    try:
        df = pd.DataFrame(historical_data)
        df["ds"] = pd.to_datetime(df["ds"])
        series = df.set_index("ds")["y"]

        # Fit ARIMA model
        model = ARIMA(series, order=(1, 1, 1))
        model_fit = model.fit()

        # Forecast
        forecast_res = model_fit.get_forecast(steps=periods)
        forecast_values = forecast_res.predicted_mean
        conf_int = forecast_res.conf_int()

        forecast_list = []
        last_date = series.index[-1]

        for i in range(periods):
            next_date = last_date + pd.DateOffset(months=i+1)
            forecast_list.append({
                "ds": next_date.strftime("%Y-%m-%d"),
                "yhat": round(float(forecast_values.iloc[i]), 2),
                "yhat_lower": round(float(conf_int.iloc[i, 0]), 2),
                "yhat_upper": round(float(conf_int.iloc[i, 1]), 2)
            })

        return {
            "historical": historical_data,
            "forecast": forecast_list
        }
    except Exception as e:
        logger.error(f"ARIMA Error: {e}")
        return {"error": "Model convergence failed. The provided data is too volatile or sparse."}
