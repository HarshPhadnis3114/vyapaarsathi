from fastapi import APIRouter, UploadFile, File, Depends, HTTPException
from sqlalchemy.orm import Session
import pandas as pd
from datetime import datetime
import io
import logging

from app.core.database import get_db
from app.core.security import get_current_user
from app.models.transaction import Transaction
from app.models.business import Business
from app.models.user import User

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/upload", tags=["Upload"])


@router.post("/transactions")
async def upload_transactions(
    business_id: int,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user)
):
    business = db.query(Business).filter(
        Business.id == business_id,
        Business.owner_id == current_user.id
    ).first()

    if not business:
        raise HTTPException(status_code=404, detail="Business not found")

    try:
        contents = await file.read()
        df = pd.read_csv(io.BytesIO(contents))
    except Exception as e:
        logger.error(f"Error reading CSV: {e}")
        raise HTTPException(status_code=400, detail="Invalid CSV file format")

    required_columns = {"date", "description", "income", "expense"}
    if not required_columns.issubset(df.columns):
        raise HTTPException(
            status_code=400,
            detail=f"CSV must contain columns: {list(required_columns)}"
        )

    transactions_to_add = []
    errors = []

    for index, row in df.iterrows():
        try:
            # Flexible date parsing
            date_str = str(row["date"]).strip()
            parsed_date = None
            for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%m/%d/%Y", "%Y/%m/%d"):
                try:
                    parsed_date = datetime.strptime(date_str, fmt).date()
                    break
                except ValueError:
                    continue
            
            if not parsed_date:
                errors.append(f"Row {index+2}: Invalid date format '{date_str}'")
                continue

            transaction = Transaction(
                date=parsed_date,
                description=str(row.get("description", ""))[:255],
                income=float(row.get("income", 0)),
                expense=float(row.get("expense", 0)),
                business_id=business.id
            )
            transactions_to_add.append(transaction)
        except Exception as e:
            errors.append(f"Row {index+2}: {str(e)}")

    if errors and len(errors) > 10:
        raise HTTPException(status_code=400, detail={"message": "Too many errors in CSV", "errors": errors[:10]})

    try:
        if transactions_to_add:
            # Bulk add for better performance
            db.add_all(transactions_to_add)
            db.commit()
    except Exception as e:
        db.rollback()
        logger.error(f"Database error during bulk upload: {e}")
        raise HTTPException(status_code=500, detail="Error saving transactions to database")

    return {
        "message": "Upload complete",
        "rows_processed": len(transactions_to_add),
        "errors": errors if errors else None
    }
