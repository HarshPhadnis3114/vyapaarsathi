from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
import logging

from app.core.database import engine, Base
from app.api.auth_routes import router as auth_router
from app.api.business_routes import router as business_router
from app.api.upload_routes import router as upload_router
from app.api.analytics_routes import router as analytics_router

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="VyaparSathi API")

# Global Exception Handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"Global error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal Server Error. Our AI engine encountered an unexpected issue."},
    )

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

Base.metadata.create_all(bind=engine)

app.include_router(auth_router)
app.include_router(business_router)
app.include_router(upload_router)
app.include_router(analytics_router)

@app.get("/")
def root():
    return {"message": "VyaparSathi Backend Running 🚀"}
