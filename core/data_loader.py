import yfinance as yf
import pandas as pd
from typing import List, Optional

def fetch_data(tickers: List[str], start_date: str, end_date: str) -> pd.DataFrame:
    """
    Fetch historical data for a list of tickers using yfinance.
    """
    data = yf.download(tickers, start=start_date, end=end_date)
    
    # Handle yfinance 0.2.x+ MultiIndex return or single ticker
    if isinstance(data.columns, pd.MultiIndex):
        if 'Adj Close' in data.columns.get_level_values(0):
            data = data['Adj Close']
    elif 'Adj Close' in data.columns:
         data = data['Adj Close']

    if isinstance(data, pd.Series):
        data = data.to_frame()
        if len(tickers) == 1:
            data.columns = tickers
    
    # Handle missing values
    data = data.ffill().bfill()
    return data

def get_market_data(tickers: List[str], period: str = "5y") -> pd.DataFrame:
    """
    Fetch market data for a given period.
    """
    data = yf.download(tickers, period=period)['Adj Close']
    if isinstance(data, pd.Series):
        data = data.to_frame()
    data = data.ffill().bfill()
    return data
