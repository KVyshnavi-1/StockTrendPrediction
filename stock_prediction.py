# Stock Trend Prediction using Random Forest


import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import yfinance as yf

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from sklearn.preprocessing import StandardScaler

# -----------------------------
# 1. Load Data
# -----------------------------
data = yf.download('AAPL', start='2018-01-01', end='2023-12-31')
data.reset_index(inplace=True)

# -----------------------------
# 2. Feature Engineering
# -----------------------------

data['Daily_Return'] = data['Close'].pct_change()

data['MA5'] = data['Close'].rolling(window=5).mean()
data['MA10'] = data['Close'].rolling(window=10).mean()
data['MA60'] = data['Close'].rolling(window=60).mean()

data['Volatility'] = data['Close'].rolling(window=10).std()

data['Price_Change'] = data['Close'] - data['Open']

data['Volume_Change'] = data['Volume'].pct_change()

# RSI Calculation
window = 14
delta = data['Close'].diff()
gain = delta.where(delta > 0, 0.0)
loss = -delta.where(delta < 0, 0.0)
avg_gain = gain.rolling(window).mean()
avg_loss = loss.rolling(window).mean()
rs = avg_gain / avg_loss
data['RSI'] = 100 - (100 / (1 + rs))

# -----------------------------
# 3. Target Variable
# -----------------------------
# 1 = price goes up tomorrow, 0 = price goes down or stays same

data['Target'] = (data['Close'].shift(-1) > data['Close']).astype(int)

data.dropna(inplace=True)

# -----------------------------
# 4. Train-Test Split (Time Series)
# -----------------------------
features = [
    'Daily_Return', 'MA5', 'MA10', 'MA60',
    'Volatility', 'Price_Change', 'Volume_Change', 'RSI'
]

X = data[features]
y = data['Target']

split_ratio = 0.7
split_index = int(len(data) * split_ratio)

X_train, X_test = X.iloc[:split_index], X.iloc[split_index:]
y_train, y_test = y.iloc[:split_index], y.iloc[split_index:]

# -----------------------------
# 5. Scaling
# -----------------------------
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# -----------------------------
# 6. Model Training
# -----------------------------
model = RandomForestClassifier(
    n_estimators=300,
    max_depth=10,
    random_state=42,
    class_weight='balanced'
)

model.fit(X_train_scaled, y_train)

# -----------------------------
# 7. Evaluation
# -----------------------------
y_pred = model.predict(X_test_scaled)

print("Classification Report:\n", classification_report(y_test, y_pred))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Accuracy Score:\n", accuracy_score(y_test, y_pred))

# -----------------------------
# 8. Feature Importance
# -----------------------------
importance = pd.Series(model.feature_importances_, index=features)
importance.sort_values().plot(kind='barh', figsize=(8, 5), title='Feature Importance')
plt.tight_layout()
plt.show()

# -----------------------------
# 9. Actual vs Predicted Trend Plot
# -----------------------------
results = data.iloc[split_index:].copy()
results['Predicted'] = y_pred

plt.figure(figsize=(12, 5))
plt.plot(results.index, results['Target'], label='Actual', alpha=0.7)
plt.plot(results.index, results['Predicted'], label='Predicted', linestyle='--')
plt.title('Actual vs Predicted Stock Trend (AAPL)')
plt.xlabel('Time Index')
plt.ylabel('Trend (0 = Down, 1 = Up)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()


# -----------------------------
# 10. Simple Backtesting Strategy
# -----------------------------

initial_capital = 10000  # starting money
capital = initial_capital
shares = 0

results['Close_Price'] = data.loc[results.index, 'Close']

portfolio_values = []

for i in range(len(results)):
    price = results['Close_Price'].iloc[i]
    signal = results['Predicted'].iloc[i]

    # Buy signal
    if signal == 1 and capital > 0:
        shares = capital / price
        capital = 0

    # Sell signal
    elif signal == 0 and shares > 0:
        capital = shares * price
        shares = 0

    total_value = capital + shares * price
    portfolio_values.append(total_value)

results['Portfolio_Value'] = portfolio_values

# Buy & Hold Strategy
buy_hold_shares = initial_capital / results['Close_Price'].iloc[0]
results['Buy_Hold_Value'] = buy_hold_shares * results['Close_Price']

# -----------------------------
# 11. Plot Strategy Performance
# -----------------------------
plt.figure(figsize=(12, 5))
plt.plot(results.index, results['Portfolio_Value'], label='ML Strategy')
plt.plot(results.index, results['Buy_Hold_Value'], label='Buy & Hold')
plt.title('Backtesting: ML Strategy vs Buy & Hold')
plt.xlabel('Time Index')
plt.ylabel('Portfolio Value ($)')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

print(f"Final ML Strategy Value: ${results['Portfolio_Value'].iloc[-1]:.2f}")
print(f"Final Buy & Hold Value: ${results['Buy_Hold_Value'].iloc[-1]:.2f}")

