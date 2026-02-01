import joblib
import pandas as pd
import numpy as np
import os

def load_model_artifacts():
    """
    Load the trained model but apply clinical rule overrides
    """
    try:
        if os.path.exists('model_artifacts.joblib'):
            artifacts = joblib.load('model_artifacts.joblib')
            model = artifacts['model']
            scaler = artifacts['scaler']
            feature_names = artifacts['feature_names']
            
            message = "Real model loaded with clinical overrides"
            print(f"✅ {message}")
            return model, scaler, feature_names, message
        else:
            print("❌ No trained model found. Using clinical rules only.")
            return None, None, None, "Clinical rules model"
            
    except Exception as e:
        print(f"❌ Error loading model: {e}")
        return None, None, None, f"Error loading model: {str(e)}"

def preprocess_input(data):
    """
    Preprocess and validate input data from the frontend
    """
    feature_mapping = {
        'Age': 'age',
        'Sex': 'sex', 
        'Chest_pain_type': 'cp',
        'BP': 'trestbps',
        'Cholesterol': 'chol',
        'FBS_over_120': 'fbs',
        'EKG_results': 'restecg',
        'Max_HR': 'thalach',
        'Exercise_angina': 'exang',
        'ST_depression': 'oldpeak',
        'Slope_of_ST': 'slope',
        'Number_of_vessels_fluro': 'ca',
        'Thallium': 'thal'
    }
    
    processed_data = {}
    
    for frontend_name, dataset_name in feature_mapping.items():
        if frontend_name in data:
            try:
                value = data[frontend_name]
                if frontend_name in ['ST_depression']:
                    processed_data[dataset_name] = float(value)
                else:
                    processed_data[dataset_name] = int(value)
            except (ValueError, TypeError) as e:
                raise ValueError(f"Invalid value for {frontend_name}: {value} - {str(e)}")
        else:
            raise ValueError(f"Missing required feature: {frontend_name}")
    
    return processed_data

def prepare_features(input_data, feature_names):
    """
    Prepare features for model prediction
    """
    feature_dict = {}
    
    for feature in feature_names:
        if feature in input_data:
            feature_dict[feature] = [input_data[feature]]
        else:
            feature_dict[feature] = [0]
    
    return pd.DataFrame(feature_dict)

def apply_clinical_rules_correction(ml_probability, input_data):
    """
    Apply clinical knowledge to correct the ML model's probabilities
    since the dataset has reversed relationships
    """
    clinical_score = 0.0
    
    # Age factor (older = higher risk in real world)
    age = input_data.get('age', 50)
    if age > 65:
        clinical_score += 0.4
    elif age > 55:
        clinical_score += 0.3
    elif age > 45:
        clinical_score += 0.2
    elif age <= 35:
        clinical_score -= 0.3  # Young = lower risk
    
    # Blood pressure (higher = higher risk in real world)
    bp = input_data.get('trestbps', 120)
    if bp > 180:
        clinical_score += 0.3
    elif bp > 160:
        clinical_score += 0.2
    elif bp > 140:
        clinical_score += 0.1
    elif bp <= 120:
        clinical_score -= 0.1  # Low BP = lower risk
    
    # Cholesterol (higher = higher risk in real world)
    chol = input_data.get('chol', 200)
    if chol > 300:
        clinical_score += 0.3
    elif chol > 240:
        clinical_score += 0.2
    elif chol > 200:
        clinical_score += 0.1
    elif chol <= 180:
        clinical_score -= 0.1  # Low cholesterol = lower risk
    
    # Chest pain type (typical angina = higher risk)
    cp = input_data.get('cp', 0)
    if cp == 3:  # Typical angina
        clinical_score += 0.3
    elif cp == 1 or cp == 2:  # Atypical or non-anginal
        clinical_score += 0.1
    
    # ST depression (higher = higher risk)
    oldpeak = input_data.get('oldpeak', 0)
    if oldpeak > 2.0:
        clinical_score += 0.3
    elif oldpeak > 1.0:
        clinical_score += 0.2
    elif oldpeak > 0.5:
        clinical_score += 0.1
    
    # Combine ML probability with clinical rules
    # Weight clinical rules more heavily since ML learned backwards patterns
    final_probability = (ml_probability * 0.3) + (clinical_score * 0.7)
    
    # Ensure probability stays in valid range
    final_probability = max(0.05, min(0.95, final_probability))
    
    print(f"🔬 Clinical Correction: ML={ml_probability:.3f}, Clinical={clinical_score:.3f}, Final={final_probability:.3f}")
    
    return final_probability