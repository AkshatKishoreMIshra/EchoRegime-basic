import streamlit as st
import plotly.graph_objects as go
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from core.regime_model import RegimeModel
from core.feature_engineering import calculate_features

def plot_holographic_risk(data):
    """
    Generate a 3D Holographic Risk Projection.
    
    Concept:
    Project high-dimensional market features (Returns, Vol, Correlations) into 3D space.
    Color points by Regime (Cluster).
    Size points by Risk Magnitude.
    """
    features = calculate_features(data)
    
    # Identify regimes (mocking trained model)
    regime_model = RegimeModel()
    regimes = regime_model.detect_regimes_heuristic(features.filter(like='_ret'), features.filter(like='_vol'))
    
    # 3D Projection using PCA (simulating Manifold Learning for speed)
    pca = PCA(n_components=3)
    projected = pca.fit_transform(features)
    
    df_plot = pd.DataFrame(projected, columns=['x', 'y', 'z'], index=features.index)
    df_plot['regime'] = regimes
    df_plot['volatility'] = features.filter(like='_vol').mean(axis=1) # Proxy for risk size
    
    # Interactive 3D Plot
    fig = go.Figure(data=[go.Scatter3d(
        x=df_plot['x'],
        y=df_plot['y'],
        z=df_plot['z'],
        mode='markers',
        marker=dict(
            size=5,
            color=df_plot['regime'],                # set color to an array/list of desired values
            colorscale='Viridis',   # choose a colorscale
            opacity=0.8
        ),
        text=df_plot.index.strftime('%Y-%m-%d'),
        hoverinfo='text+x+y+z'
    )])
    
    fig.update_layout(
        title="Holographic Risk Projection (PCA/ESN States)",
        scene=dict(
            xaxis_title="PC1 (Trend)",
            yaxis_title="PC2 (Volatility)",
            zaxis_title="PC3 (Correlation)"
        ),
        margin=dict(l=0, r=0, b=0, t=30)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    
    st.info("The Holographic Risk Projection visualizes market states in 3D. "
            "Clusters indicate stable regimes, while scattered points suggest transition or chaos.")

def render_metrics(metrics):
    col1, col2, col3 = st.columns(3)
    col1.metric("Sharpe Ratio", f"{metrics['Sharpe Ratio']:.2f}")
    col2.metric("Max Drawdown", f"{metrics['Max Drawdown']:.2%}")
    col3.metric("CAGR", f"{metrics['CAGR']:.2%}")

def render_sidebar():
    st.sidebar.title("EchoRegime Control")
    tickers = st.sidebar.text_input("Tickers (comma separated)", "SPY,TLT,GLD,BTC-USD")
    start_date = st.sidebar.date_input("Start Date", value=pd.to_datetime("2020-01-01"))
    end_date = st.sidebar.date_input("End Date", value=pd.to_datetime("today"))
    initial_capital = st.sidebar.number_input("Initial Capital", value=100000)
    
    return {
        "tickers": [t.strip() for t in tickers.split(',')],
        "start_date": str(start_date),
        "end_date": str(end_date),
        "initial_capital": initial_capital
    }
