import pandas as pd
import matplotlib.pyplot as plt

from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.arima.model import ARIMA

# Load dataset
df = pd.read_csv("financial_data1.csv")

# Convert Date column
df['Date'] = pd.to_datetime(df['Date'])

# Set Date as index
df.set_index('Date', inplace=True)

# Select Price column
series = df['Price'].astype(float)

# Plot original data
plt.figure(figsize=(10, 5))
plt.plot(series)
plt.title("Historical Financial Data")
plt.xlabel("Date")
plt.ylabel("Price")
plt.show()

# Decompose time series
result = seasonal_decompose(
    series,
    model='additive',
    period=7
)

result.plot()
plt.show()

# Build ARIMA model
model = ARIMA(series, order=(5, 1, 0))
model_fit = model.fit()

# Forecast next 10 days
forecast = model_fit.forecast(steps=10)

print("Next 10 Days Forecast:")
print(forecast)

# Plot forecast
plt.figure(figsize=(10, 5))
plt.plot(series, label="Historical Data")
plt.plot(forecast, color='red', label="Forecast")
plt.title("ARIMA Financial Forecast")
plt.xlabel("Date")
plt.ylabel("Price")
plt.legend()
plt.show()