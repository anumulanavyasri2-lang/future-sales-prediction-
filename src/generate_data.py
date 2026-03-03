import pandas as pd
import numpy as np
from datetime import datetime, timedelta

def generate_synthetic_data(start_date='2024-01-01', periods=800, output_path='data/retail_sales.csv'):
    """
    Generate synthetic daily sales data with trend, seasonality, and noise.
    """
    np.random.seed(42)
    dates = pd.date_range(start=start_date, periods=periods, freq='D')
    
    # 1. Upward Trend
    trend = np.linspace(50, 200, periods)
    
    # 2. Weekly Seasonality (Higher sales on weekends)
    weekly_seasonality = 20 * np.sin(2 * np.pi * dates.dayofweek / 7) + 10 * (dates.dayofweek >= 5)
    
    # 3. Yearly Seasonality (Peaks in summer and end of year)
    yearly_seasonality = 30 * np.sin(2 * np.pi * dates.dayofyear / 365) + 40 * np.exp(-((dates.dayofyear - 355)**2) / 100)
    
    # 4. Random Noise
    noise = np.random.normal(0, 15, periods)
    
    sales = trend + weekly_seasonality + yearly_seasonality + noise
    sales = np.maximum(sales, 0)  # No negative sales
    
    df = pd.DataFrame({'date': dates, 'sales': sales})
    df.to_csv(output_path, index=False)
    print(f"Synthetic data generated and saved to {output_path}")

if __name__ == "__main__":
    import os
    if not os.path.exists('data'):
        os.makedirs('data')
    generate_synthetic_data()
