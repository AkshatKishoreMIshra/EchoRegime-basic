import numpy as np
import pandas as pd

class RiskEngine:
    def __init__(self, target_volatility=0.10, max_drawdown=0.15):
        self.target_volatility = target_volatility
        self.max_drawdown = max_drawdown
        self.peak_value = -np.inf
        
    def apply_risk_controls(self, weights, current_portfolio_value, current_volatility):
        """
        Apply volatility targeting and drawdown control.
        """
        # Update peak
        if current_portfolio_value > self.peak_value:
            self.peak_value = current_portfolio_value
            
        # Drawdown check
        drawdown = (self.peak_value - current_portfolio_value) / self.peak_value
        if drawdown > self.max_drawdown:
            print(f"Drawdown {drawdown:.2%} exceeds max {self.max_drawdown:.2%}. Cutting exposure.")
            weights = weights * 0.5 # Cut exposure by half
            
        # Volatility targeting
        if current_volatility > self.target_volatility:
            scaler = self.target_volatility / current_volatility
            print(f"Volatility {current_volatility:.2%} exceeds target {self.target_volatility:.2%}. Scaling by {scaler:.2f}")
            weights = weights * scaler
            
        return weights
