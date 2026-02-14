from fastapi import APIRouter
from app.schemas.request_models import RiskRequest

router = APIRouter()

@router.post("/risk")
async def get_risk(request: RiskRequest):
    return {"status": "Risk analysis not fully implemented via API yet, use Dashboard"}
