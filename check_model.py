import joblib
import pandas as pd
import numpy as np
from model_utils import preprocess_input, prepare_features, apply_clinical_rules_correction

def check_model_behavior():
    # Load model artifacts
    artifacts = joblib.load('model_artifacts.joblib')
    model = artifacts['model']
    feature_names = artifacts['feature_names']
    
    print("🔍 Analyzing Corrected Model & Pipeline Behavior...")
    
    # Test extreme cases using frontend keys
    test_cases = [
        ("Very Low Risk (35F, perfect vitals)", {
            "Age": 35, "Sex": 0, "Chest_pain_type": 0, "BP": 110, "Cholesterol": 180,
            "FBS_over_120": 0, "EKG_results": 0, "Max_HR": 175, "Exercise_angina": 0,
            "ST_depression": 0.0, "Slope_of_ST": 2, "Number_of_vessels_fluro": 0, "Thallium": 3
        }),
        ("Low Risk (45F, normal)", {
            "Age": 45, "Sex": 0, "Chest_pain_type": 0, "BP": 120, "Cholesterol": 200,
            "FBS_over_120": 0, "EKG_results": 0, "Max_HR": 160, "Exercise_angina": 0,
            "ST_depression": 0.5, "Slope_of_ST": 2, "Number_of_vessels_fluro": 0, "Thallium": 3
        }),
        ("Moderate Risk (58M, some flags)", {
            "Age": 58, "Sex": 1, "Chest_pain_type": 1, "BP": 145, "Cholesterol": 260,
            "FBS_over_120": 0, "EKG_results": 1, "Max_HR": 140, "Exercise_angina": 0,
            "ST_depression": 1.5, "Slope_of_ST": 1, "Number_of_vessels_fluro": 1, "Thallium": 7
        }),
        ("High Risk (67M, multiple flags)", {
            "Age": 67, "Sex": 1, "Chest_pain_type": 3, "BP": 180, "Cholesterol": 320,
            "FBS_over_120": 1, "EKG_results": 2, "Max_HR": 110, "Exercise_angina": 1,
            "ST_depression": 3.8, "Slope_of_ST": 0, "Number_of_vessels_fluro": 3, "Thallium": 6
        }),
        ("Very High Risk (70M, worst case)", {
            "Age": 70, "Sex": 1, "Chest_pain_type": 3, "BP": 190, "Cholesterol": 350,
            "FBS_over_120": 1, "EKG_results": 2, "Max_HR": 100, "Exercise_angina": 1,
            "ST_depression": 4.5, "Slope_of_ST": 0, "Number_of_vessels_fluro": 3, "Thallium": 6
        })
    ]
    
    for case_name, raw_data in test_cases:
        # Preprocess input (maps keys and encodes Thallium correctly)
        input_data = preprocess_input(raw_data)
        
        # Prepare features for RandomForest
        df_input = prepare_features(input_data, feature_names)
        
        # ML Raw Probability
        ml_probability = model.predict_proba(df_input)[0][1]
        
        # Final Probability with clinical overrides
        final_probability = apply_clinical_rules_correction(ml_probability, input_data)
        
        print(f"\n{case_name}:")
        print(f"  Raw ML Prob       : {ml_probability*100:.1f}%")
        print(f"  Final Clinical Prob: {final_probability*100:.1f}%")
        print(f"  Prediction         : {'DISEASE' if final_probability > 0.5 else 'HEALTHY'}")

if __name__ == "__main__":
    check_model_behavior()