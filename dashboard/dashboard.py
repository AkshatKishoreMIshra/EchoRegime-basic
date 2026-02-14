import streamlit as st
import pandas as pd
import sys
import os

# Add the project root directory to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from components import render_sidebar, plot_holographic_risk, render_metrics
from core.data_loader import fetch_data
from core.backtester import Backtester

st.set_page_config(page_title="EchoRegime Dashboard", layout="wide")

st.title("EchoRegime: Autonomous Adaptive Portfolio & Risk Engine")

inputs = render_sidebar()

if st.button("Run Simulation"):
    with st.spinner("Fetching data and running EchoRegime simulation..."):
        # 1. Fetch Data
        data = fetch_data(inputs["tickers"], inputs["start_date"], inputs["end_date"])
        
        if data.empty:
            st.error("No data fetched. Please check tickers and date range.")
        elif len(data) < 252:
            st.error("Insufficient data for simulation. Please select a date range longer than 1 year (252 trading days).")
        else:
            # 2. Run Backtest
            backtester = Backtester(data, initial_capital=inputs["initial_capital"])
            results, weights = backtester.run_backtest()
            metrics = backtester.calculate_metrics(results['Portfolio Value'])
            
            # 3. Visualization
            # Metrics
            st.header("Performance Metrics")
            render_metrics(metrics)
            
            # Portfolio Value
            st.header("Portfolio Performance")
            st.line_chart(results['Portfolio Value'])
            
            # Holographic Risk
            st.header("Holographic Risk Projection")
            plot_holographic_risk(data)
            
            # Allocation
            st.header("Allocation History")
            st.area_chart(weights)
            
            # Explanation
            st.header("System Explanation")
            st.success("Simulation complete. The system autonomously detected regimes and adjusted allocations. "
                       "See 'Holographic Risk Projection' for state visualization.")
    
