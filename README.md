# EchoRegime

EchoRegime is a comprehensive platform for financial regime analysis, allocation, and risk management.

## Structure

- **app/**: FastAPI backend.
    - `main.py`: Entry point.
    - `routes/`: API endpoints for regime, allocation, risk, and backtesting.
    - `schemas/`: Pydantic models.
- **core/**: Core logic modules.
    - `regime_model.py`: ESN model for regime detection.
    - `allocation_engine.py`: Portfolio allocation logic.
    - `risk_engine.py`: Risk assessment.
    - `backtester.py`: Backtesting engine.
    - `shap_explainer.py`: Model explainability.
- **dashboard/**: Streamlit frontend.
    - `dashboard.py`: Main dashboard application.
    - `components.py`: UI components.
- **data/**: Data storage.
- **models/**: Trained models.
- **notebooks/`: Research and experiments.
- **tests/**: Unit tests.

## Running the App

To run the backend:
```bash
uvicorn app.main:app --reload
```

To run the dashboard:
```bash
streamlit run dashboard/dashboard.py
```
