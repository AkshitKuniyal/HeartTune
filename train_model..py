import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load and prepare the heart disease dataset"""
    try:
        df = pd.read_csv('heart.csv')
        print(f"✅ Dataset loaded successfully: {df.shape[0]} samples, {df.shape[1]} features")
        
        # Deduplicate to prevent data leakage
        initial_count = df.shape[0]
        df = df.drop_duplicates().reset_index(drop=True)
        print(f"✅ Deduplicated dataset: {df.shape[0]} samples (removed {initial_count - df.shape[0]} duplicates)")
        
        return df
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

def main():
    print("🚀 Starting corrected Heart Disease Prediction Model Training...")
    
    df = load_and_prepare_data()
    if df is None:
        return
        
    target_column = 'target'
    if target_column not in df.columns:
        print(f"❌ Target column '{target_column}' not found")
        return
        
    # Invert target so 1 = disease, 0 = healthy
    X = df.drop(target_column, axis=1)
    y = 1 - df[target_column]
    feature_names = list(X.columns)
    
    print(f"\n🎯 Features: {feature_names}")
    print(f"Target: {target_column} (Inverted: 1 = Disease, 0 = Healthy)")
    print(f"Feature matrix shape: {X.shape}")
    
    # Split data stratifying by y
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"📊 Train set: {X_train.shape[0]} samples")
    print(f"📊 Test set: {X_test.shape[0]} samples")
    
    # Train Random Forest with hyperparameter limits to prevent overfitting
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=5,            # Limit depth to prevent memorization
        min_samples_split=8,
        min_samples_leaf=4,
        max_features='sqrt',
        random_state=42
    )
    
    model.fit(X_train, y_train)
    
    # Evaluate model
    y_pred = model.predict(X_test)
    y_pred_proba = model.predict_proba(X_test)[:, 1]
    
    test_acc = accuracy_score(y_test, y_pred)
    test_auc = roc_auc_score(y_test, y_pred_proba)
    
    print(f"\n🎯 Test Set Performance:")
    print(f"Accuracy: {test_acc:.4f} ({test_acc*100:.2f}%)")
    print(f"AUC: {test_auc:.4f}")
    
    # Cross validation
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(model, X, y, cv=skf, scoring='accuracy')
    print(f"5-Fold CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
    
    print("\n📈 Classification Report:")
    print(classification_report(y_test, y_pred, target_names=['Healthy', 'Disease']))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"Confusion Matrix:\n{cm}")
    
    # Save artifacts
    artifacts = {
        'model': model,
        'scaler': None,  # RandomForest doesn't require scaling
        'feature_names': feature_names,
        'model_name': 'Constrained Random Forest'
    }
    joblib.dump(artifacts, 'model_artifacts.joblib')
    
    # Compatibility saves
    joblib.dump(model, 'heart_disease_model.joblib')
    joblib.dump(feature_names, 'feature_names.joblib')
    print("\n✅ Saved model artifacts to model_artifacts.joblib")

if __name__ == '__main__':
    main()