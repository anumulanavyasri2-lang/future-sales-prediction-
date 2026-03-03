import pandas as pd
import numpy as np

def create_features(df, label=None):
    """
    Create time series features based on date and sales.
    """
    df = df.copy()
    
    # 1. Temporal Features
    df['dayofweek'] = df['date'].dt.dayofweek
    df['month'] = df['date'].dt.month
    df['quarter'] = df['date'].dt.quarter
    df['year'] = df['date'].dt.year
    df['dayofyear'] = df['date'].dt.dayofyear
    df['dayofmonth'] = df['date'].dt.day
    df['weekofyear'] = df['date'].dt.isocalendar().week.astype(int)
    
    # 2. Lag Features
    df['lag_1'] = df['sales'].shift(1)
    df['lag_7'] = df['sales'].shift(7)
    df['lag_30'] = df['sales'].shift(30)
    
    # 3. Rolling Statistics
    df['roll_mean_7'] = df['sales'].shift(1).rolling(window=7).mean()
    df['roll_mean_30'] = df['sales'].shift(1).rolling(window=30).mean()
    df['roll_std_7'] = df['sales'].shift(1).rolling(window=7).std()
    
    # Drop rows with NaN values created by lag/rolling
    df = df.dropna().reset_index(drop=True)
    
    return df

if __name__ == "__main__":
    from preprocessing import load_data, handle_missing_values
    data = load_data('data/retail_sales.csv')
    data = handle_missing_values(data)
    features_df = create_features(data)
    print("Feature engineering complete. Columns:", features_df.columns.tolist())
    print(features_df.head())
