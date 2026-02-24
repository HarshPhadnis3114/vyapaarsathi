from sqlalchemy.orm import Session
from sqlalchemy import func, extract
from app.models.transaction import Transaction


def calculate_kpis(db: Session, business_id: int):
    total_income = db.query(func.sum(Transaction.income)) \
        .filter(Transaction.business_id == business_id) \
        .scalar() or 0

    total_expense = db.query(func.sum(Transaction.expense)) \
        .filter(Transaction.business_id == business_id) \
        .scalar() or 0

    net_cash = total_income - total_expense

    return {
        "total_income": round(total_income, 2),
        "total_expense": round(total_expense, 2),
        "net_cash": round(net_cash, 2)
    }


def monthly_breakdown(db: Session, business_id: int):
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
    cumulative_cash = 0

    for row in results:
        income = row.income or 0
        expense = row.expense or 0
        net = income - expense
        cumulative_cash += net

        data.append({
            "year": int(row.year),
            "month": int(row.month),
            "income": round(income, 2),
            "expense": round(expense, 2),
            "net": round(net, 2),
            "cumulative_cash": round(cumulative_cash, 2)
        })

    return data