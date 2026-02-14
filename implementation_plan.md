# EchoRegime Implementation Plan

## Goal
Implement the fully functional EchoRegime system, including data ingestion, ESN-based regime detection, dynamic allocation, risk management, and a Streamlit dashboard with "Holographic Risk Projection".

## User Review Required
> [!IMPORTANT]
> The system requires historical market data. I will use `yfinance` to pull data for standard assets (SPY, TLT, GLD, BTC-USD) by default.

## Proposed Changes

### 1. Dependencies [requirements.txt](file:///c:/Users/user/Desktop/h1/requirements.txt)
- Add `yfinance`, `plotly`, `scipy`, `statsmodels`.

### 2. Core Logic [core/]
#### [NEW] [data_loader.py](file:///c:/Users/user/Desktop/h1/core/data_loader.py)
- `fetch_data(tickers, start, end)`: Fetch data using `yfinance`.
- `preprocess_data(df)`: Handle missing values.

#### [NEW] [feature_engineering.py](file:///c:/Users/user/Desktop/h1/core/feature_engineering.py)
- `calculate_returns(df)`
- `calculate_volatility(df, window)`
- `calculate_indicators(df)`: MA, RSI, etc.

#### [NEW] [regime_model.py](file:///c:/Users/user/Desktop/h1/core/regime_model.py)
- `EchoStateNetwork`: A numpy-based ESN implementation for regime detection.
- `detect_regime(features)`: Returns regime label (Low Vol, High Vol, Crash, etc.).

#### [NEW] [allocation_engine.py](file:///c:/Users/user/Desktop/h1/core/allocation_engine.py)
- `calculate_allocation(regime, risk_profile)`: Dynamic weights based on regime.
- `risk_parity_weights(cov_matrix)`: Base allocation method.

#### [NEW] [risk_engine.py](file:///c:/Users/user/Desktop/h1/core/risk_engine.py)
- `apply_volatility_targeting(weights, current_vol, target_vol)`
- `check_drawdown(current_value, peak_value)`

#### [NEW] [backtester.py](file:///c:/Users/user/Desktop/h1/core/backtester.py)
- `run_backtest(data, allocation_model, risk_model)`: Rolling window backtest simulation.
- Calculate metrics: Sharpe, Drawdown, CAGR.

#### [NEW] [shap_explainer.py](file:///c:/Users/user/Desktop/h1/core/shap_explainer.py)
- Simple feature importance explanation for the regime decisions.

### 3. API [app/routes/]
- Update `regime.py`, `allocation.py`, `risk.py`, `backtest.py` to use the Core modules.

### 4. Dashboard [dashboard/]
#### [MODIFY] [dashboard.py](file:///c:/Users/user/Desktop/h1/dashboard/dashboard.py)
- Main UI layout.
- Inputs: Tickers, Date Range, Risk Parameters.
- Visualizations: Portfolio Value, Drawdown, Regime Chart.

#### [NEW] [components.py](file:///c:/Users/user/Desktop/h1/dashboard/components.py)
- `plot_holographic_risk()`: 3D Plotly scatter plot of ESN states/risk factors.
- Review components.

## Verification Plan
- **Manual Verification**: Run Streamlit dashboard and step through the workflow (Fetch Data -> Train ESN -> Backtest).
- **Automated Checks**: Ensure all modules import correctly and basic functions run without error.
