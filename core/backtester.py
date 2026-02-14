import pandas as pd
import numpy as np
from core.allocation_engine import AllocationEngine
from core.risk_engine import RiskEngine
from core.regime_model import RegimeModel
from core.feature_engineering import calculate_features

class Backtester:
    def __init__(self, data, initial_capital=100000):
        self.data = data
        self.initial_capital = initial_capital
        self.allocation_engine = AllocationEngine(data.columns)
        self.risk_engine = RiskEngine()
        self.regime_model = RegimeModel()
        
    def run_backtest(self):
        """
        Run a rolling window backtest.
        """
        features = calculate_features(self.data)
        
        # Train regime model initially (warm-up)
        warmup = 252 # 1 year
        if len(self.data) < warmup:
            raise ValueError("Not enough data details for backtest.")
            
        portfolio_values = [self.initial_capital]
        current_capital = self.initial_capital
        weights_history = []
        regimes_history = []
        
        # Simple walk-forward
        for t in range(warmup, len(self.data)):
            current_date = self.data.index[t]
            current_prices = self.data.iloc[:t+1]
            current_returns = current_prices.pct_change().dropna()
            current_vol = current_returns.std() * np.sqrt(252) # Annualized vol of assets
            
            # Detect regime (using recent window)
            recent_features = features.iloc[t-warmup:t]
            # Mock implicit regime training for backtest speed
            # In a real scenario, we'd retrain/update ESN here
            # For this MVP, we use the heuristic function or pre-trained model
            est_regime = 1 if current_vol.mean() > 0.15 else 0 # Simple mock
            regimes_history.append(est_regime)
            
            # Allocation
            weights = self.allocation_engine.get_allocation(est_regime, current_prices)
            
            # Risk Management
            # Calculate portfolio volatility
            port_vol = np.sqrt(np.dot(weights.T, np.dot(current_returns.cov() * 252, weights)))
            weights = self.risk_engine.apply_risk_controls(weights, portfolio_values[-1], port_vol)
            weights_history.append(weights)
            
            # Calculate next day return
            if t < len(self.data) - 1:
                next_ret = self.data.iloc[t+1] / self.data.iloc[t] - 1
                port_ret = np.dot(weights, next_ret)
                current_capital *= (1 + port_ret)
                portfolio_values.append(current_capital)
                
        results = pd.DataFrame({
            'Portfolio Value': portfolio_values
        }, index=self.data.index[warmup:])
        
        return results, pd.DataFrame(weights_history, index=self.data.index[warmup:])

    def calculate_metrics(self, portfolio_values):
        returns = portfolio_values.pct_change().dropna()
        sharpe = returns.mean() / returns.std() * np.sqrt(252)
        drawdown = (portfolio_values / portfolio_values.cummax()) - 1
        max_drawdown = drawdown.min()
        cagr = (portfolio_values.iloc[-1] / portfolio_values.iloc[0]) ** (252/len(portfolio_values)) - 1
        
        return {
            "Sharpe Ratio": sharpe,
            "Max Drawdown": max_drawdown,
            "CAGR": cagr
        }
