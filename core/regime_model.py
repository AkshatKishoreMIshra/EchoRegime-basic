import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import Ridge

class EchoStateNetwork(BaseEstimator, TransformerMixin):
    def __init__(self, n_reservoir=100, spectral_radius=0.95, sparsity=0, leak_rate=1.0, random_state=None):
        self.n_reservoir = n_reservoir
        self.spectral_radius = spectral_radius
        self.sparsity = sparsity
        self.leak_rate = leak_rate
        self.random_state = random_state
        self.W_in = None
        self.W = None
        self.states = None
        
    def _init_weights(self, n_inputs):
        np.random.seed(self.random_state)
        # Input weights
        self.W_in = (np.random.rand(self.n_reservoir, n_inputs) * 2 - 1)
        
        # Reservoir weights
        self.W = np.random.rand(self.n_reservoir, self.n_reservoir) - 0.5
        # Sparsity
        self.W[np.random.rand(*self.W.shape) < self.sparsity] = 0
        # Spectral radius
        radius = np.max(np.abs(np.linalg.eigvals(self.W)))
        self.W *= self.spectral_radius / radius
        
    def fit(self, X, y=None):
        X = np.array(X) # Ensure numpy array
        n_samples, n_features = X.shape
        self._init_weights(n_features)
        
        self.states = np.zeros((n_samples, self.n_reservoir))
        x = np.zeros(self.n_reservoir)
        
        for t in range(n_samples):
            u = X[t]
            x_new = np.tanh(np.dot(self.W_in, u) + np.dot(self.W, x))
            x = (1 - self.leak_rate) * x + self.leak_rate * x_new
            self.states[t] = x
            
        return self
        
    def transform(self, X):
        X = np.array(X) # Ensure numpy array
        n_samples = X.shape[0]
        states = np.zeros((n_samples, self.n_reservoir))
        x = np.zeros(self.n_reservoir)
        
        for t in range(n_samples):
            u = X[t]
            x_new = np.tanh(np.dot(self.W_in, u) + np.dot(self.W, x))
            x = (1 - self.leak_rate) * x + self.leak_rate * x_new
            states[t] = x
            
        return states

class RegimeModel:
    def __init__(self, n_regimes=3):
        self.esn = EchoStateNetwork(n_reservoir=50, random_state=42)
        self.readout = Ridge(alpha=1.0)
        self.n_regimes = n_regimes
        
    def train(self, features, target_regimes):
        """
        Train the ESN to detect regimes. 
        Note: requires 'target_regimes' which can be derived from realized volatility/trend.
        """
        states = self.esn.fit_transform(features)
        self.readout.fit(states, target_regimes)
        
    def predict_regime(self, features):
        states = self.esn.transform(features)
        return self.readout.predict(states)

    def detect_regimes_heuristic(self, returns, volatility):
        """
        Simple heuristic to label regimes for training:
        0: Low Vol / Bull
        1: High Vol / Bear
        2: Crash
        """
        # Handle multivariate case by taking the mean across assets
        if isinstance(returns, pd.DataFrame):
            returns = returns.mean(axis=1)
        if isinstance(volatility, pd.DataFrame):
            volatility = volatility.mean(axis=1)

        labels = np.zeros(len(returns))
        vol_threshold = volatility.quantile(0.7)
        crash_threshold = returns.quantile(0.05)
        
        for i in range(len(returns)):
            if volatility.iloc[i] > vol_threshold:
                labels[i] = 1 # High Vol
            
            if returns.iloc[i] < crash_threshold:
                labels[i] = 2 # Crash
                
        return labels
