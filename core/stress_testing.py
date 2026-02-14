import pandas as pd
import numpy as np

class StressTester:
    def __init__(self, data):
        self.data = data
        
    def run_shock_scenario(self, shock_factor=0.95):
        """
        Simulate a one-day market crash (e.g., -5%).
        """
        shocked_data = self.data.copy()
        shocked_data.iloc[-1] = shocked_data.iloc[-1] * shock_factor
        return shocked_data
        
    def simulate_volatility_spike(self, multiplier=1.5):
        """
        Simulate a period of increased volatility.
        """
        # This is a bit complex to 'inject' into raw prices directly without a generative model.
        # For MVP, we can just modify the returns and reconstruct prices.
        returns = self.data.pct_change().dropna()
        shocked_returns = returns * multiplier
        
        # Reconstruct prices (simplified)
        shocked_prices = self.data.iloc[0] * (1 + shocked_returns).cumprod()
        return shocked_prices
