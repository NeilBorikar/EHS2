import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense

df = pd.read_csv("financial_data1.csv")
df["Date"] = pd.to_datetime(df["Date"])
df = df.sort_values("Date").set_index("Date")
series = df["Price"].astype(float)
plt.plot(series.index, series.values)
plt.title("Historical Financial Prices")
plt.show()
if len(series) >= 14:
    decomposition = seasonal_decompose(series.asfreq("D").interpolate(), model="additive", period=7)
    decomposition.plot()
    plt.show()
split = int(len(series) * 0.8)
train, test = series.iloc[:split], series.iloc[split:]
arima = ARIMA(train, order=(2, 1, 2)).fit()
arima_pred = arima.forecast(steps=len(test))
scaler = MinMaxScaler()
train_scaled = scaler.fit_transform(train.to_numpy().reshape(-1, 1))
test_scaled = scaler.transform(test.to_numpy().reshape(-1, 1))
def create_sequences(values, window=3):
    X, y = [], []
    for i in range(len(values) - window):
        X.append(values[i:i + window])
        y.append(values[i + window])
    return np.array(X), np.array(y)
window = 3
X_train, y_train = create_sequences(train_scaled, window)
context = np.concatenate([train_scaled[-window:], test_scaled])
X_test, y_test = create_sequences(context, window)
model = Sequential([LSTM(50, activation="tanh", input_shape=(window, 1)), Dense(1)])
model.compile(optimizer="adam", loss="mse")
model.fit(X_train, y_train, epochs=10, batch_size=1, verbose=1)
lstm_pred = scaler.inverse_transform(model.predict(X_test, verbose=0)).flatten()
actual = scaler.inverse_transform(y_test.reshape(-1, 1)).flatten()
results = pd.DataFrame({"Model": ["ARIMA", "LSTM"], "MAE": [mean_absolute_error(test, arima_pred), mean_absolute_error(actual, lstm_pred)], "RMSE": [np.sqrt(mean_squared_error(test, arima_pred)), np.sqrt(mean_squared_error(actual, lstm_pred))]})
print(results)
plt.plot(test.index, test.values, label="Actual")
plt.plot(test.index, np.asarray(arima_pred), label="ARIMA")
plt.plot(test.index, lstm_pred, label="LSTM")
plt.legend()
plt.title("ARIMA vs LSTM Forecasting")
plt.show()
