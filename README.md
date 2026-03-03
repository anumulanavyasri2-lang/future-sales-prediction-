# Future Sales Prediction Project 📈

A production-ready time series forecasting system designed to predict daily sales for retail businesses. This project implements multiple forecasting models, evaluates their performance, and provides a sleek interactive dashboard for business stakeholders.

## 🚀 Features
- **Data Pipeline**: Automated synthetic data generation with trend, weekly/yearly seasonality, and noise.
- **Preprocessing**: Robust handling of datetime conversion, missing values, and chronological sorting.
- **Feature Engineering**: Automated generation of lag features, rolling statistics, and temporal indices.
- **Modeling**: Comparison of multiple algorithms including:
  - Naive Baseline
  - SARIMA (Seasonal ARIMA)
  - Random Forest Regressor
  - XGBoost
- **Interactive Dashboard**: Professional Streamlit UI with Plotly charts, sidebar controls, and KPI metrics.
- **Business Insights**: Automated extraction of trends and seasonality patterns.

## 📁 Project Structure
```text
/data                     # Raw and processed datasets
/src                      # Core forecasting logic
  ├── preprocessing.py    # Data cleaning and loading
  ├── feature_engineering.py # Feature creation
  ├── models.py           # Model definitions
  ├── evaluation.py       # Metrics and comparison
  └── main.py             # Pipeline orchestration
/app                      # Web application
  └── streamlit_app.py    # Streamlit dashboard
/notebooks                # Data exploration (EDA)
requirements.txt          # Project dependencies
README.md                 # Documentation
```

## 🛠️ Installation & Usage

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the Forecasting Pipeline**:
   ```bash
   python src/main.py
   ```
   This will generate data, train models, and output a comparison table.

3. **Launch the Dashboard**:
   ```bash
   streamlit run app/streamlit_app.py
   ```

## 📊 Model Comparison Results
Our initial evaluation showed that **SARIMA** provided the most accurate forecasts for seasonal retail data:

| Model | MAE | RMSE | MAPE (%) |
| :--- | :--- | :--- | :--- |
| SARIMA | 9.39 | 11.98 | 4.35 |
| Naive | 15.18 | 19.82 | 7.17 |
| Random Forest | 15.85 | 18.71 | 6.98 |
| XGBoost | 16.82 | 19.84 | 7.39 |

## 💡 Business Insights
- **Seasonality**: Sales peak significantly on weekends and during the summer months.
- **Trend**: The 20% annual growth rate suggests high market demand.
- **Strategy**: Inventory levels should be buffered by 15% starting Thursday to prepare for weekend surges.

## 🚧 Limitations & Future Work
- **External Factors**: Model currently does not account for external events like promotions or weather.
- **LSTM**: Integration of Deep Learning models (LSTM) once compatible with newer Python environments.
- **Scalability**: Extend to multiple products and stores using a hierarchical forecasting approach.

---
*Developed for B.Tech AIML Major Project & Portfolio.*
