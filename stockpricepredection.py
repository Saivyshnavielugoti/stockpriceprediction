# Install required libraries:
# pip install yfinance pandas matplotlib scikit-learn

import yfinance as yf
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

# Download stock data
stock = yf.download("AAPL", start="2022-01-01", end="2025-01-01")

# Keep only closing prices
stock = stock[['Close']]
stock['Days'] = range(len(stock))

# Features and target
X = stock[['Days']]
y = stock['Close']

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = LinearRegression()
model.fit(X_train, y_train)

# Predict next 30 days
future_days = pd.DataFrame(
    range(len(stock), len(stock)+30),
    columns=['Days']
)

predictions = model.predict(future_days)

# Plot actual stock prices
plt.figure(figsize=(10,5))
plt.plot(stock['Close'], label='Historical Prices')

# Plot predicted prices
future_index = range(len(stock), len(stock)+30)
plt.plot(future_index, predictions, label='Predicted Prices')

plt.xlabel("Days")
plt.ylabel("Stock Price")
plt.title("Stock Price Prediction")
plt.legend()
plt.show()

# Print predicted values
print("\nPredicted Future Prices:")
for i, price in enumerate(predictions[:10]):
    print(f"Day {i+1}: ${price[0]:.2f}")