import pandas as pd
import numpy as np

def load_data(file_path):
    """
    Load data from a CSV file and convert the date column to datetime.
    """
    df = pd.read_csv(file_path)
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values('date')
    return df

def handle_missing_values(df):
    """
    Check for and handle missing values in the sales column.
    """
    if df['sales'].isnull().any():
        df['sales'] = df['sales'].interpolate(method='linear')
    return df

def time_based_split(df, test_size=30):
    """
    Perform a time-based train-test split.
    test_size: number of days for testing (default 30 days).
    """
    df = df.sort_values('date')
    train = df.iloc[:-test_size]
    test = df.iloc[-test_size:]
    return train, test

if __name__ == "__main__":
    # Example usage/test
    data = load_data('data/retail_sales.csv')
    data = handle_missing_values(data)
    train, test = time_based_split(data)
    print(f"Data split: Train {len(train)} rows, Test {len(test)} rows.")
