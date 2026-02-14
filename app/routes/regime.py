from fastapi import APIRouter, HTTPException
from app.schemas.request_models import RegimeRequest
from core.data_loader import fetch_data
from core.feature_engineering import calculate_features
from core.regime_model import RegimeModel
import pandas as pd

router = APIRouter()
regime_model = RegimeModel()

@router.post("/regime")
async def get_regime(request: RegimeRequest):
    try:
        data = fetch_data(request.tickers, request.start_date, request.end_date)
        if data.empty:
            raise HTTPException(status_code=400, detail="No data found")
            
        features = calculate_features(data)
        if features.empty:
            raise HTTPException(status_code=400, detail="Not enough data for features")
            
        # For demo, we use heuristic detection as we don't have a trained valid ESN model file yet
        # in a real app, we'd load a pre-trained model
        regimes = regime_model.detect_regimes_heuristic(features.filter(like='_ret'), features.filter(like='_vol'))
        
        return {
            "status": "success",
            "last_regime": int(regimes[-1]),
            "regime_history": regimes.tolist()
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
