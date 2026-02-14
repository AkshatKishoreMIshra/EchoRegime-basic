import numpy as np
import pandas as pd
from scipy.optimize import minimize

def risk_parity_weights(cov_matrix):
    """
    Calculate risk parity weights.
    """
    n = cov_matrix.shape[0]
    initial_weights = np.ones(n) / n
    
    def risk_budget_objective(weights, args):
        cov_matrix = args[0]
        portfolio_volatility = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))
        marginal_risk_contribution = np.dot(cov_matrix, weights) / portfolio_volatility
        risk_contribution = weights * marginal_risk_contribution
        risk_target = portfolio_volatility / n
        return np.sum((risk_contribution - risk_target)**2)
    
    constraints = ({'type': 'eq', 'fun': lambda x: np.sum(x) - 1},
                   {'type': 'ineq', 'fun': lambda x: x})
                   
    result = minimize(risk_budget_objective, initial_weights, args=[cov_matrix], method='SLSQP', constraints=constraints)
    return result.x

class AllocationEngine:
    def __init__(self, tickers):
        self.tickers = tickers
        
    def get_allocation(self, regime, current_data):
        """
        Determine allocation based on regime.
        Regime 0 (Low Vol): Risk Parity / Growth
        Regime 1 (High Vol): Defensive
        Regime 2 (Crash): Cash / Safe Haven
        """
        returns = current_data.pct_change().dropna()
        cov_matrix = returns.cov()
        
        base_weights = risk_parity_weights(cov_matrix.values)
        weights = pd.Series(base_weights, index=self.tickers)
        
        if regime == 0:
            # Boost equity/growth
            pass 
        elif regime == 1:
            # Shift to defensive (e.g., lower weights on high beta)
            # Simple heuristic: reduce all weights, increased cash (implied)
            weights = weights * 0.8
        elif regime == 2:
            # Crash mode: severe reduction
            weights = weights * 0.2
            
        return weights
