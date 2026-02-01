import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score
import joblib
import warnings
warnings.filterwarnings('ignore')

def load_and_prepare_data():
    """Load and prepare the heart disease dataset"""
    try:
        # Load the dataset
        df = pd.read_csv('heart.csv')
        print(f"✅ Dataset loaded successfully: {df.shape[0]} samples, {df.shape[1]} features")
        
        # Display basic info
        print("\n📊 Dataset Info:")
        print(f"Columns: {list(df.columns)}")
        print(f"Target variable distribution:\n{df['target'].value_counts()}")
        print(f"\nMissing values:\n{df.isnull().sum()}")
        
        return df
    except Exception as e:
        print(f"❌ Error loading dataset: {e}")
        return None

def explore_data(df):
    """Explore the dataset characteristics"""
    print("\n🔍 Data Exploration:")
    print(f"Dataset shape: {df.shape}")
    print(f"\nData types:\n{df.dtypes}")
    print(f"\nBasic statistics:\n{df.describe()}")
    
    # Check for any missing values
    if df.isnull().sum().sum() > 0:
        print(f"⚠️ Missing values found: {df.isnull().sum().sum()}")
        # Fill missing values with median for numerical columns
        for column in df.select_dtypes(include=[np.number]).columns:
            df[column].fillna(df[column].median(), inplace=True)
    else:
        print("✅ No missing values found")
    
    return df

def train_models(X_train, X_test, y_train, y_test):
    """Train multiple models and select the best one"""
    models = {
        'Random Forest': RandomForestClassifier(random_state=42),
        'Gradient Boosting': GradientBoostingClassifier(random_state=42),
        'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
        'SVM': SVC(probability=True, random_state=42)
    }
    
    # Scale features for models that require it
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    best_model = None
    best_score = 0
    best_model_name = ""
    results = {}
    
    print("\n🤖 Training Models...")
    
    for name, model in models.items():
        # Use scaled data for SVM and Logistic Regression
        if name in ['SVM', 'Logistic Regression']:
            X_tr = X_train_scaled
            X_te = X_test_scaled
        else:
            X_tr = X_train
            X_te = X_test
            
        # Train model
        model.fit(X_tr, y_train)
        
        # Predictions
        y_pred = model.predict(X_te)
        y_pred_proba = model.predict_proba(X_te)[:, 1]
        
        # Calculate metrics
        accuracy = accuracy_score(y_test, y_pred)
        auc_score = roc_auc_score(y_test, y_pred_proba)
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_tr, y_train, cv=5, scoring='accuracy')
        
        results[name] = {
            'model': model,
            'accuracy': accuracy,
            'auc': auc_score,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
        
        print(f"\n{name}:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  AUC: {auc_score:.4f}")
        print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")
        
        # Update best model
        if auc_score > best_score:
            best_score = auc_score
            best_model = model
            best_model_name = name
            best_scaler = scaler if name in ['SVM', 'Logistic Regression'] else None
    
    print(f"\n🏆 Best Model: {best_model_name} (AUC: {best_score:.4f})")
    
    return best_model, best_model_name, results, best_scaler

def hyperparameter_tuning(X_train, y_train):
    """Perform hyperparameter tuning for the best model type"""
    print("\n🎯 Performing Hyperparameter Tuning...")
    
    # Use Random Forest for tuning (usually performs well on tabular data)
    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4]
    }
    
    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(rf, param_grid, cv=5, scoring='accuracy', n_jobs=-1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Best cross-validation score: {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_

def save_model_artifacts(model, scaler, feature_names, model_name):
    """Save the trained model and artifacts"""
    artifacts = {
        'model': model,
        'scaler': scaler,
        'feature_names': feature_names,
        'model_name': model_name
    }
    
    joblib.dump(artifacts, 'model_artifacts.joblib')
    print(f"✅ Model artifacts saved as 'model_artifacts.joblib'")
    
    # Also save individual components for compatibility
    joblib.dump(model, 'heart_disease_model.joblib')
    if scaler:
        joblib.dump(scaler, 'scaler.joblib')
    joblib.dump(feature_names, 'feature_names.joblib')
    
    print("✅ Individual model components saved")

def main():
    """Main function to train the heart disease prediction model"""
    print("🚀 Starting Heart Disease Prediction Model Training...")
    
    # Step 1: Load data
    df = load_and_prepare_data()
    if df is None:
        return
    
    # Step 2: Explore data
    df = explore_data(df)
    
    # Step 3: Prepare features and target
    # Assuming the target column is named 'target' (common in heart disease datasets)
    # If your column name is different, change it here
    target_column = 'target'
    
    if target_column not in df.columns:
        print(f"❌ Target column '{target_column}' not found in dataset")
        print(f"Available columns: {list(df.columns)}")
        return
    
    X = df.drop(target_column, axis=1)
    y = df[target_column]
    feature_names = list(X.columns)
    
    print(f"\n🎯 Features: {feature_names}")
    print(f"Target: {target_column}")
    print(f"Feature matrix shape: {X.shape}")
    print(f"Target distribution: {y.value_counts().to_dict()}")
    
    # Step 4: Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n📊 Train set: {X_train.shape[0]} samples")
    print(f"📊 Test set: {X_test.shape[0]} samples")
    
    # Step 5: Train models
    best_model, best_model_name, results, scaler = train_models(X_train, X_test, y_train, y_test)
    
    # Step 6: Hyperparameter tuning
    tuned_model = hyperparameter_tuning(X_train, y_train)
    
    # Evaluate tuned model
    y_pred_tuned = tuned_model.predict(X_test)
    y_pred_proba_tuned = tuned_model.predict_proba(X_test)[:, 1]
    
    tuned_accuracy = accuracy_score(y_test, y_pred_tuned)
    tuned_auc = roc_auc_score(y_test, y_pred_proba_tuned)
    
    print(f"\n🎯 Tuned Model Performance:")
    print(f"Accuracy: {tuned_accuracy:.4f}")
    print(f"AUC: {tuned_auc:.4f}")
    
    # Use the tuned model if it's better
    if tuned_auc > results[best_model_name]['auc']:
        best_model = tuned_model
        best_model_name = "Tuned Random Forest"
        print("✅ Using tuned model as the final model")
    
    # Step 7: Final evaluation
    print(f"\n📈 Final Model Evaluation:")
    print(classification_report(y_test, best_model.predict(X_test)))
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, best_model.predict(X_test))
    print(f"Confusion Matrix:\n{cm}")
    
    # Step 8: Save model artifacts
    save_model_artifacts(best_model, scaler, feature_names, best_model_name)
    
    print(f"\n✅ Model training completed successfully!")
    print(f"🎯 Final Model: {best_model_name}")
    print(f"📊 Feature Names: {feature_names}")

if __name__ == "__main__":
    main()