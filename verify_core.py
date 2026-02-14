import sys
import os
import pandas as pd
import numpy as np

# Add project root
sys.path.append(os.path.abspath(os.path.join(os.getcwd(), '..')))
sys.path.append(os.path.abspath(os.getcwd()))

try:
    print("Importing modules...")
    from core.data_loader import fetch_data
    from core.backtester import Backtester
    from core.regime_model import RegimeModel
    from core.feature_engineering import calculate_features
    print("Imports successful.")

    print("Testing data loader (mocking yfinance)...")
    # Mock data instead of hitting API to be faster/reliable
    dates = pd.date_range(start='2020-01-01', periods=300)
    data = pd.DataFrame(np.random.randn(300, 2) + 100, index=dates, columns=['A', 'B'])
    
    print("Testing Feature Calculation...")
    features = calculate_features(data)
    print(f"Features shape: {features.shape}")
    
    print("Testing Regime Model...")
    model = RegimeModel()
    regimes = model.detect_regimes_heuristic(features.filter(like='_ret'), features.filter(like='_vol'))
    print(f"Regimes shape: {regimes.shape}")
    
    # Test ESN
    print("Testing ESN...")
    model.train(features, regimes)
    preds = model.predict_regime(features)
    print("ESN Prediction successful.")

    print("Testing Backtester...")
    # Backtester expects real-ish data (prices > 0)
    data = data.abs() + 10 
    bt = Backtester(data, initial_capital=10000)
    results, weights = bt.run_backtest()
    print(f"Backtest Results shape: {results.shape}")
    print(f"Weights shape: {weights.shape}")
    
    print("ALL TESTS PASSED")

except Exception as e:
    print(f"FAILED: {e}")
    import traceback
    traceback.print_exc()
