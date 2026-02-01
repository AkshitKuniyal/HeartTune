import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib

def debug_data_issues():
    """Check for data quality issues"""
    df = pd.read_csv('heart.csv')
    
    print("🔍 DATA DEBUG ANALYSIS")
    print("=" * 50)
    
    # 1. Check target distribution by key features
    print("\n1. Target Distribution by Age Groups:")
    df['age_group'] = pd.cut(df['age'], bins=[0, 45, 55, 65, 100])
    print(df.groupby('age_group')['target'].mean())
    
    print("\n2. Target Distribution by Blood Pressure:")
    df['bp_group'] = pd.cut(df['trestbps'], bins=[0, 120, 140, 200])
    print(df.groupby('bp_group')['target'].mean())
    
    print("\n3. Target Distribution by Cholesterol:")
    df['chol_group'] = pd.cut(df['chol'], bins=[0, 200, 240, 600])
    print(df.groupby('chol_group')['target'].mean())
    
    print("\n4. Target Distribution by Chest Pain Type:")
    print(df.groupby('cp')['target'].mean())
    
    print("\n5. Correlation with Target:")
    correlations = df.corr()['target'].sort_values(ascending=False)
    print(correlations)
    
    return df

def train_simple_model(df):
    """Train a simple model with feature analysis"""
    
    # Prepare features and target
    X = df.drop('target', axis=1)
    y = df['target']
    
    # Remove temporary grouping columns
    X = X.drop(['age_group', 'bp_group', 'chol_group'], axis=1, errors='ignore')
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    
    print(f"\n🎯 Training Data: {X_train.shape[0]} samples")
    print(f"🎯 Test Data: {X_test.shape[0]} samples")
    
    # Train Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    
    print(f"\n📊 Model Performance:")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.4f}")
    print(f"Mean predicted probability for class 1: {y_proba.mean():.4f}")
    
    # Feature importance
    feature_importance = pd.DataFrame({
        'feature': X.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    
    print(f"\n⭐ Feature Importance:")
    print(feature_importance)
    
    return model, X.columns.tolist()

def test_model_on_cases(model, feature_names):
    """Test the model on our risk scenarios"""
    
    test_cases = [
        ("Very Low Risk", [35, 0, 0, 110, 180, 0, 0, 175, 0, 0.0, 2, 0, 3]),
        ("Low Risk", [45, 0, 0, 120, 200, 0, 0, 160, 0, 0.5, 2, 0, 3]),
        ("Moderate Risk", [58, 1, 1, 145, 260, 0, 1, 140, 0, 1.5, 1, 1, 7]),
        ("High Risk", [67, 1, 3, 180, 320, 1, 2, 110, 1, 3.8, 0, 3, 6]),
        ("Very High Risk", [70, 1, 3, 190, 350, 1, 2, 100, 1, 4.5, 0, 3, 6])
    ]
    
    print(f"\n🧪 MODEL TESTING ON RISK SCENARIOS:")
    print("=" * 50)
    
    for case_name, features in test_cases:
        df_test = pd.DataFrame([features], columns=feature_names)
        probability = model.predict_proba(df_test)[0][1]
        prediction = model.predict(df_test)[0]
        
        print(f"\n{case_name}:")
        print(f"  Features: Age={features[0]}, CP={features[2]}, BP={features[3]}, MaxHR={features[7]}")
        print(f"  Probability: {probability:.3f} ({probability*100:.1f}%)")
        print(f"  Prediction: {prediction} ({'Disease' if prediction == 1 else 'No Disease'})")
        
        # Show key contributing features
        if hasattr(model, 'feature_importances_'):
            top_features = list(zip(feature_names, model.feature_importances_))
            top_features.sort(key=lambda x: x[1], reverse=True)
            print(f"  Top 3 features: {[f[0] for f in top_features[:3]]}")

def main():
    print("🚀 DEBUGGING HEART DISEASE MODEL")
    print("=" * 50)
    
    # Step 1: Analyze data patterns
    df = debug_data_issues()
    
    # Step 2: Train a simple model
    model, feature_names = train_simple_model(df)
    
    # Step 3: Test on our scenarios
    test_model_on_cases(model, feature_names)
    
    # Step 4: Save the new model
    artifacts = {
        'model': model,
        'scaler': None,  # Random Forest doesn't need scaling
        'feature_names': feature_names,
        'model_name': 'Debugged Random Forest'
    }
    
    joblib.dump(artifacts, 'model_artifacts_debug.joblib')
    print(f"\n✅ Debugged model saved as 'model_artifacts_debug.joblib'")

if __name__ == "__main__":
    main()