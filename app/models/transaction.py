from sqlalchemy import Column, Integer, Float, String, Date, ForeignKey
from sqlalchemy.orm import relationship
from app.core.database import Base


class Transaction(Base):
    __tablename__ = "transactions"

    id = Column(Integer, primary_key=True, index=True)
    date = Column(Date, nullable=False)
    description = Column(String, nullable=True)
    income = Column(Float, default=0)
    expense = Column(Float, default=0)

    business_id = Column(Integer, ForeignKey("businesses.id"))
    business = relationship("Business")