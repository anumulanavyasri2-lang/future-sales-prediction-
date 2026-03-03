import pandas as pd
import numpy as np
from statsmodels.tsa.statespace.sarimax import SARIMAX
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

class NaiveModel:
    """
    Naive Baseline: Forecasts the last observed value.
    """
    def __init__(self):
        self.last_value = None

    def fit(self, y):
        self.last_value = y.iloc[-1]

    def predict(self, horizon=30):
        return np.full(horizon, self.last_value)

def train_sarima(train_series, order=(1, 1, 1), seasonal_order=(1, 1, 1, 7)):
    """
    Train a SARIMA model.
    """
    model = SARIMAX(train_series, order=order, seasonal_order=seasonal_order)
    model_fit = model.fit(disp=False)
    return model_fit

def train_random_forest(X_train, y_train):
    """
    Train a Random Forest Regressor.
    """
    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# Placeholder for LSTM if needed, but since tensorflow is missing, we might use XGBoost instead
def train_xgboost(X_train, y_train):
    """
    Train an XGBoost Regressor.
    """
    from xgboost import XGBRegressor
    model = XGBRegressor(n_estimators=100, learning_rate=0.05, max_depth=5, random_state=42)
    model.fit(X_train, y_train)
    return model
