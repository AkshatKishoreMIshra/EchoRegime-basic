import shap
import pandas as pd
from core.regime_model import RegimeModel

class ShapExplainer:
    def __init__(self, model):
        self.model = model
        
    def explain_prediction(self, features):
        """
        Explain the ESN prediction using SHAP (KernelExplainer as ESN is not tree-based).
        """
        # Depending on ESN structure, might need a custom wrapper function for SHAP
        # Because ESN is recurrent, standard SHAP on 'features' row-by-row might be an approximation.
        
        def model_predict(X):
            return self.model.predict_regime(X)
            
        explainer = shap.KernelExplainer(model_predict, shap.kmeans(features, 10))
        shap_values = explainer.shap_values(features)
        
        return shap_values, explainer.expected_value
