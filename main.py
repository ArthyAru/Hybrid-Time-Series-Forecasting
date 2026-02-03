import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_squared_error
from data_factory import generate_synthetic_data, get_prophet_residuals
from models import build_lstm_model, run_sarima

# 1. Setup
df = generate_synthetic_data()
train_size = int(len(df) * 0.8)
window = 14

# 2. Extract Residuals
res_df, p_forecast = get_prophet_residuals(df, train_size)

# 3. Scale & Windowing for LSTM
scaler = MinMaxScaler(feature_range=(-1, 1))
scaled_res = scaler.fit_transform(res_df['residuals'].values.reshape(-1, 1))

X, y = [], []
for i in range(len(scaled_res) - window):
    X.append(scaled_res[i:i+window])
    y.append(scaled_res[i+window])
X, y = np.array(X), np.array(y)

# Split
X_train, X_test = X[:train_size-window], X[train_size-window:]
y_train, y_test = y[:train_size-window], y[train_size-window:]

# 4. Train Hybrid
model = build_lstm_model((window, 1))
model.fit(X_train, y_train, epochs=15, verbose=0)
res_preds = scaler.inverse_transform(model.predict(X_test))

# 5. Final Hybrid Forecast
hybrid_forecast = p_forecast['yhat'].iloc[train_size:].values + res_preds.flatten()

# 6. Benchmarking
sarima_preds = run_sarima(df['y'].iloc[:train_size], len(df)-train_size)

# Metrics Function
def evaluate(actual, pred, train_y, name):
    rmse = np.sqrt(mean_squared_error(actual, pred))
    mae = np.mean(np.abs(actual - pred))
    naive_mae = np.mean(np.abs(np.diff(train_y)))
    mase = mae / naive_mae
    print(f"{name} -> RMSE: {rmse:.4f}, MASE: {mase:.4f}")

actuals = df['y'].iloc[train_size:].values
evaluate(actuals, p_forecast['yhat'].iloc[train_size:], df['y'].iloc[:train_size], "Prophet")
evaluate(actuals, sarima_preds, df['y'].iloc[:train_size], "SARIMA")
evaluate(actuals, hybrid_forecast, df['y'].iloc[:train_size], "HYBRID")