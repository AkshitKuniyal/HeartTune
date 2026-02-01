import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin

class FallbackModel(BaseEstimator, ClassifierMixin):
    """
    A simple fallback model that uses rule-based scoring when the real model isn't available
    """
    
    def __init__(self):
        self.classes_ = [0, 1]
    
    def fit(self, X, y):
        # This is a dummy method for compatibility
        return self
    
    def predict(self, X):
        # Simple rule-based prediction for fallback
        probabilities = self.predict_proba(X)
        return (probabilities[:, 1] > 0.5).astype(int)
    
    def predict_proba(self, X):
        """
        Simple rule-based probability estimation based on known risk factors
        """
        n_samples = X.shape[0]
        probabilities = []
        
        for i in range(n_samples):
            # Extract features (assuming standard order)
            age = X[i, 0] if X.shape[1] > 0 else 50
            bp = X[i, 3] if X.shape[1] > 3 else 120
            cholesterol = X[i, 4] if X.shape[1] > 4 else 200
            max_hr = X[i, 7] if X.shape[1] > 7 else 150
            st_depression = X[i, 9] if X.shape[1] > 9 else 0
            
            # Simple risk scoring
            risk_score = 0
            
            # Age factor
            if age > 55: risk_score += 0.2
            elif age > 45: risk_score += 0.1
            
            # Blood pressure factor
            if bp > 140: risk_score += 0.2
            elif bp > 130: risk_score += 0.1
            
            # Cholesterol factor
            if cholesterol > 240: risk_score += 0.2
            elif cholesterol > 200: risk_score += 0.1
            
            # Max heart rate factor (lower is worse)
            if max_hr < 120: risk_score += 0.2
            elif max_hr < 140: risk_score += 0.1
            
            # ST depression factor
            if st_depression > 2: risk_score += 0.3
            elif st_depression > 1: risk_score += 0.2
            
            # Cap the probability
            probability = min(0.95, risk_score)
            probabilities.append([1 - probability, probability])
        
        return np.array(probabilities)