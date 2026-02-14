from fastapi import APIRouter, HTTPException
from app.schemas.request_models import AllocationRequest
from core.allocation_engine import AllocationEngine
from core.data_loader import fetch_data 
# In a real app, data fetching might be separate or passed in. 
# For simplicity, we might need recent data to calc covariance.

router = APIRouter()

@router.post("/allocation")
async def get_allocation(request: AllocationRequest):
    try:
        # Mocking data fetch for allocation calculation (need covariance)
        # Ideally, we pass recent price data or covariance matrix
        # For this demo, we'll fetch last 6 months of data
        data = fetch_data(request.tickers, "2023-01-01", "2023-12-31") # Placeholder dates, should be dynamic
        
        engine = AllocationEngine(request.tickers)
        weights = engine.get_allocation(request.regime, data)
        
        return {"allocation": weights.to_dict()}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
