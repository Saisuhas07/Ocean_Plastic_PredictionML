import pandas as pd
import numpy as np
import os
import joblib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

def main():
    print("--- Phase 5: Model Selection and Training (Target Log-Transformed) ---")
    
    dataset_path = "data/processed/Master_dataset_encoded.csv"
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Encoded dataset not found at {dataset_path}. Please run previous phases first.")
        
    df = pd.read_csv(dataset_path)
    print(f"Loaded dataset with {df.shape[0]} rows and {df.shape[1]} columns.")
    
    exclude_cols = ['grand_total', 'empty', 'hdpe', 'ldpe', 'o', 'pet', 'pp', 'ps', 'pvc']
    feature_cols = [col for col in df.columns if col not in exclude_cols]
    
    X = df[feature_cols]
    y = df['grand_total']
    
    y_log = np.log1p(y)
    
    print("\nFeatures used for training:")
    for i, col in enumerate(feature_cols, 1):
        print(f"  {i}. {col}")
    print(f"Target variable: grand_total (Applied log1p transformation)")
    
    X_train, X_test, y_train, y_test = train_test_split(X, y_log, test_size=0.2, random_state=42)
    print(f"\nTraining set size: {X_train.shape[0]} samples")
    print(f"Testing set size: {X_test.shape[0]} samples")
    
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    os.makedirs("models", exist_ok=True)
    joblib.dump(scaler, "models/scaler.pkl")
    print("Saved feature scaler to 'models/scaler.pkl'")
    
    models = {
        "Linear Regression": LinearRegression(),
        "Random Forest Regressor": RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost Regressor": XGBRegressor(n_estimators=100, learning_rate=0.1, random_state=42, n_jobs=-1)
    }
    
    results = {}
    best_log_r2 = -float('inf')
    best_model_name = None
    best_model_obj = None
    
    print("\n--- Training and Evaluation ---")
    for name, model in models.items():
        print(f"Training {name}...")
        model.fit(X_train_scaled, y_train)
        
        y_pred_log = model.predict(X_test_scaled)
        
        mae_log = mean_absolute_error(y_test, y_pred_log)
        rmse_log = np.sqrt(mean_squared_error(y_test, y_pred_log))
        r2_log = r2_score(y_test, y_pred_log)
        
        y_test_orig = np.expm1(y_test)
        y_pred_orig = np.expm1(y_pred_log)
        y_pred_orig = np.clip(y_pred_orig, 0, None)
        
        mae_orig = mean_absolute_error(y_test_orig, y_pred_orig)
        rmse_orig = np.sqrt(mean_squared_error(y_test_orig, y_pred_orig))
        r2_orig = r2_score(y_test_orig, y_pred_orig)
        
        results[name] = {
            "MAE_log": mae_log,
            "R2_log": r2_log,
            "MAE_orig": mae_orig,
            "RMSE_orig": rmse_orig,
            "R2_orig": r2_orig
        }
        
        print(f"  {name} Results:")
        print(f"    [Log Space]      MAE: {mae_log:.4f} | R2 Score: {r2_log:.4f}")
        print(f"    [Original Scale] MAE: {mae_orig:.2f} | R2 Score: {r2_orig:.4f}")
        
        if r2_log > best_log_r2:
            best_log_r2 = r2_log
            best_model_name = name
            best_model_obj = model
            
    print("\n--- Model Performance Comparison ---")
    print(f"{'Model Name':<25} | {'Log R2':<10} | {'Orig MAE':<10} | {'Orig R2':<10}")
    print("-" * 65)
    for name, metrics in results.items():
        print(f"{name:<25} | {metrics['R2_log']:<10.4f} | {metrics['MAE_orig']:<10.2f} | {metrics['R2_orig']:<10.4f}")
        
    print(f"\nBest Model (based on Log R2): {best_model_name} (Log R2 = {best_log_r2:.4f})")
    
    best_model_path = "models/best_model.pkl"
    joblib.dump(best_model_obj, best_model_path)
    print(f"Successfully saved the best model ({best_model_name}) to '{best_model_path}'")
    
    if hasattr(best_model_obj, 'feature_importances_'):
        importances = best_model_obj.feature_importances_
        indices = np.argsort(importances)[::-1]
        
        print("\n--- Feature Importances (from best model) ---")
        for f in range(X.shape[1]):
            print(f"{f+1:2d}. {feature_cols[indices[f]]:<25} : {importances[indices[f]]:.4f}")
    elif hasattr(best_model_obj, 'coef_'):
        coefs = best_model_obj.coef_
        indices = np.argsort(np.abs(coefs))[::-1]
        print("\n--- Feature Coefficients (from Linear Regression) ---")
        for f in range(X.shape[1]):
            print(f"{f+1:2d}. {feature_cols[indices[f]]:<25} : {coefs[indices[f]]:.4f}")

if __name__ == "__main__":
    main()
