import joblib
import pandas as pd
import numpy as np

def check_model_behavior():
    # Load the model
    artifacts = joblib.load('model_artifacts.joblib')
    model = artifacts['model']
    
    print("🔍 Analyzing Model Behavior...")
    
    # Test extreme cases
    test_cases = [
        ("Very Low Risk", [35, 0, 0, 110, 180, 0, 0, 175, 0, 0.0, 2, 0, 3]),
        ("Low Risk", [45, 0, 0, 120, 200, 0, 0, 160, 0, 0.5, 2, 0, 3]),
        ("Moderate Risk", [58, 1, 1, 145, 260, 0, 1, 140, 0, 1.5, 1, 1, 7]),
        ("High Risk", [67, 1, 3, 180, 320, 1, 2, 110, 1, 3.8, 0, 3, 6]),
        ("Very High Risk", [70, 1, 3, 190, 350, 1, 2, 100, 1, 4.5, 0, 3, 6])
    ]
    
    feature_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal']
    
    for case_name, features in test_cases:
        df = pd.DataFrame([features], columns=feature_names)
        probability = model.predict_proba(df)[0][1]
        prediction = model.predict(df)[0]
        
        print(f"\n{case_name}:")
        print(f"  Probability: {probability:.3f} ({probability*100:.1f}%)")
        print(f"  Prediction: {prediction} ({'Disease' if prediction == 1 else 'No Disease'})")
        print(f"  Key Features - Age: {features[0]}, CP: {features[2]}, BP: {features[3]}, MaxHR: {features[7]}")

if __name__ == "__main__":
    check_model_behavior()