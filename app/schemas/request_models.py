from pydantic import BaseModel
from typing import List, Optional

class RegimeRequest(BaseModel):
    tickers: List[str]
    start_date: str
    end_date: str

class AllocationRequest(BaseModel):
    regime: int
    tickers: List[str]

class BacktestRequest(BaseModel):
    tickers: List[str]
    initial_capital: float = 100000.0
    start_date: str
    end_date: str

class RiskRequest(BaseModel):
    weights: dict
    portfolio_value: float
