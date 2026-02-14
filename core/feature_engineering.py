import pandas as pd
import numpy as np

def calculate_returns(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Calculate daily logarithmic returns.
    """
    return np.log(prices / prices.shift(1)).dropna()

def calculate_volatility(returns: pd.DataFrame, window: int = 21) -> pd.DataFrame:
    """
    Calculate rolling volatility (annualized).
    """
    return returns.rolling(window=window).std() * np.sqrt(252)

def calculate_moving_averages(prices: pd.DataFrame, windows: list = [50, 200]) -> pd.DataFrame:
    """
    Calculate Simple Moving Averages.
    """
    ma_df = pd.DataFrame(index=prices.index)
    for window in windows:
        for col in prices.columns:
            ma_df[f'{col}_SMA_{window}'] = prices[col].rolling(window=window).mean()
    return ma_df

def calculate_features(prices: pd.DataFrame) -> pd.DataFrame:
    """
    Generate a feature set for the regime model.
    """
    returns = calculate_returns(prices)
    volatility = calculate_volatility(returns)
    
    features = pd.concat([returns, volatility], axis=1).dropna()
    features.columns = [f'{c}_ret' for c in returns.columns] + [f'{c}_vol' for c in volatility.columns]
    
    return features
