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
                if frontend_name == 'Thallium':
                    # Map frontend values (3: Normal, 6: Fixed, 7: Reversible)
                    # to dataset values (2: Normal, 1: Fixed, 3: Reversible)
                    thal_map = {3: 2, 6: 1, 7: 3}
                    processed_data[dataset_name] = thal_map.get(int(value), 2)
                elif frontend_name in ['ST_depression']:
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
    Apply clinical guidelines as a calibration buffer and safety net to the ML model's probabilities.
    Since the ML model is now trained in the correct direction, clinical rules act as adjustments.
    """
    adjustment = 0.0
    
    # Age factor (older = higher risk)
    age = input_data.get('age', 50)
    if age > 65:
        adjustment += 0.10
    elif age > 55:
        adjustment += 0.05
    elif age <= 35:
        adjustment -= 0.10  # Young = lower risk
    
    # Blood pressure factor
    bp = input_data.get('trestbps', 120)
    if bp > 170:
        adjustment += 0.10
    elif bp > 145:
        adjustment += 0.05
    elif bp <= 110:
        adjustment -= 0.05
    
    # Cholesterol factor
    chol = input_data.get('chol', 200)
    if chol > 280:
        adjustment += 0.08
    elif chol <= 180:
        adjustment -= 0.05
    
    # Combine ML probability with clinical adjustment
    final_probability = ml_probability + adjustment
    
    # Safety Net: absolute clinical indicators (high probability floor if present)
    cp = input_data.get('cp', 0)
    ca = input_data.get('ca', 0)
    oldpeak = input_data.get('oldpeak', 0.0)
    exang = input_data.get('exang', 0)
    
    # If severe EKG abnormalities, chest pain, or blocked major vessels, establish risk floor
    if cp == 3 or ca >= 2 or oldpeak > 3.0 or exang == 1:
        final_probability = max(final_probability, 0.70)
    elif cp == 0 and ca == 0 and oldpeak < 0.5:
        # If asymptomatic, no blocked vessels, low ST depression -> lower risk ceiling
        final_probability = min(final_probability, 0.35)
        
    # Ensure probability stays in valid range [0.05, 0.95]
    final_probability = max(0.05, min(0.95, final_probability))
    
    print(f"🔬 Clinical Correction: ML={ml_probability:.3f}, Adj={adjustment:+.3f}, Final={final_probability:.3f}")
    
    return final_probability