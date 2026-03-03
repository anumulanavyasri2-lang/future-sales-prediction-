import os
import pandas as pd
import numpy as np
import joblib
from preprocessing import load_data, handle_missing_values, time_based_split
from feature_engineering import create_features
from models import NaiveModel, train_sarima, train_random_forest, train_xgboost
from evaluation import evaluate_model, compare_models

def main():
    # 1. Load and Preprocess
    print("Loading data...")
    df = load_data('data/retail_sales.csv')
    df = handle_missing_values(df)
    
    # split data first for SARIMAX (which uses time series directly)
    train_df, test_df = time_based_split(df)
    
    # 2. Feature Engineering (for Regressors)
    print("Engineering features...")
    features_df = create_features(df)
    train_feat, test_feat = time_based_split(features_df)
    
    X_train = train_feat.drop(['date', 'sales'], axis=1)
    y_train = train_feat['sales']
    X_test = test_feat.drop(['date', 'sales'], axis=1)
    y_test = test_feat['sales']
    
    # 3. Modeling
    results = []
    
    # A. Naive
    print("Training Naive Model...")
    naive = NaiveModel()
    naive.fit(train_df['sales'])
    naive_pred = naive.predict(len(test_df))
    results.append(evaluate_model(test_df['sales'], naive_pred, "Naive Baseline"))
    
    # B. SARIMA
    print("Training SARIMA Model...")
    sarima_fit = train_sarima(train_df['sales'])
    sarima_pred = sarima_fit.forecast(steps=len(test_df))
    results.append(evaluate_model(test_df['sales'], sarima_pred, "SARIMA"))
    
    # C. Random Forest
    print("Training Random Forest...")
    rf_model = train_random_forest(X_train, y_train)
    rf_pred = rf_model.predict(X_test)
    results.append(evaluate_model(y_test, rf_pred, "Random Forest"))
    
    # D. XGBoost
    print("Training XGBoost...")
    try:
        xgb_model = train_xgboost(X_train, y_train)
        xgb_pred = xgb_model.predict(X_test)
        results.append(evaluate_model(y_test, xgb_pred, "XGBoost"))
        # Save XGBoost as best model if it performs well (example)
        joblib.dump(xgb_model, 'src/best_model.pkl')
    except Exception as e:
        print(f"XGBoost failed: {e}")
    
    # 4. Compare
    comparison = compare_models(results)
    print("\nModel Comparison:")
    print(comparison)
    
    # Save the comparison
    comparison.to_csv('data/model_comparison.csv', index=False)
    print("\nComparison saved to data/model_comparison.csv")

if __name__ == "__main__":
    main()
