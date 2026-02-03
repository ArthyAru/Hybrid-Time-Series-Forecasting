import numpy as np
import pandas as pd
from prophet import Prophet

def generate_synthetic_data(days=1000):
    np.random.seed(42)
    time = pd.date_range(start='2021-01-01', periods=days, freq='D')
    
    # Components: Trend + Yearly + Weekly + Noise/Outliers
    trend = 0.05 * np.arange(days)
    yearly = 10 * np.sin(2 * np.pi * np.arange(days) / 365.25)
    weekly = 3 * np.sin(2 * np.pi * np.arange(days) / 7)
    noise = np.random.normal(0, 1.5, days)
    
    y = trend + yearly + weekly + noise
    # Add Outliers
    y[np.random.choice(days, 10)] += 25 
    
    return pd.DataFrame({'ds': time, 'y': y})

def get_prophet_residuals(df, train_size):
    train_df = df.iloc[:train_size]
    m = Prophet(yearly_seasonality=True, weekly_seasonality=True)
    m.fit(train_df)
    
    future = m.make_future_dataframe(periods=len(df)-train_size)
    forecast = m.predict(future)
    
    res_df = df.merge(forecast[['ds', 'yhat']], on='ds')
    res_df['residuals'] = res_df['y'] - res_df['yhat']
    return res_df, forecast
