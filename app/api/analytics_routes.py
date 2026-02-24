from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.business import Business
from app.models.user import User

from app.services.metrics_service import calculate_kpis, monthly_breakdown
from app.services.forecasting_service import forecast_cashflow
from app.services.simulation_service import monte_carlo_simulation
from app.services.risk_model_service import classify_risk
from app.services.shap_explainer_service import explain_risk
router = APIRouter(prefix="/analytics", tags=["Analytics"])


def validate_business(db: Session, business_id: int, current_user: User):
    business = db.query(Business).filter(
        Business.id == business_id,
        Business.owner_id == current_user.id
    ).first()

    if not business:
        raise HTTPException(status_code=404, detail="Business not found")

    return business


@router.get("/kpis")
def get_kpis(
    business_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    validate_business(db, business_id, current_user)
    return calculate_kpis(db, business_id)


@router.get("/monthly")
def get_monthly(
    business_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    validate_business(db, business_id, current_user)
    return monthly_breakdown(db, business_id)


@router.get("/forecast")
def get_forecast(
    business_id: int,
    periods: int = 3,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    validate_business(db, business_id, current_user)
    return forecast_cashflow(db, business_id, periods)


@router.get("/simulation")
def get_simulation(
    business_id: int,
    periods: int = 6,
    simulations: int = 1000,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    validate_business(db, business_id, current_user)
    return monte_carlo_simulation(db, business_id, periods, simulations)
@router.get("/risk")
def get_risk(
    business_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    validate_business(db, business_id, current_user)
    return classify_risk(db, business_id)
@router.get("/risk/explain")
def explain_risk_endpoint(
    business_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    validate_business(db, business_id, current_user)
    return explain_risk(db, business_id)