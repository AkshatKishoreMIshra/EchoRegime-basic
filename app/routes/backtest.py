from fastapi import APIRouter, HTTPException
from app.schemas.request_models import BacktestRequest
from core.data_loader import fetch_data
from core.backtester import Backtester

router = APIRouter()

@router.post("/backtest")
async def run_backtest(request: BacktestRequest):
    try:
        data = fetch_data(request.tickers, request.start_date, request.end_date)
        backtester = Backtester(data, request.initial_capital)
        results, weights = backtester.run_backtest()
        metrics = backtester.calculate_metrics(results['Portfolio Value'])
        
        return {
            "metrics": metrics,
            "final_value": results['Portfolio Value'].iloc[-1]
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
