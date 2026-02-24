from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session
from app.core.database import get_db
from app.core.security import get_current_user
from app.models.business import Business
from app.models.user import User

router = APIRouter(prefix="/business", tags=["Business"])


@router.post("/create")
def create_business(
    name: str,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    new_business = Business(
        name=name,
        owner_id=current_user.id
    )

    db.add(new_business)
    db.commit()
    db.refresh(new_business)

    return {
        "message": "Business created",
        "business_id": new_business.id
    }

@router.get("/me")
def get_my_business(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    business = db.query(Business).filter(Business.owner_id == current_user.id).first()
    if not business:
        return {"business_id": None}
    return {
        "business_id": business.id,
        "name": business.name
    }
