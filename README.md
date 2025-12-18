# Stock Trend Prediction using Machine Learning

This project predicts whether a stock’s price will go **up or down the next day**
using technical indicators and a Random Forest classifier.

## Dataset
- Apple Inc. (AAPL)
- Source: Yahoo Finance
- Time Period: 2018 – 2023

## Features Used
- Daily Return
- Moving Averages (MA5, MA10, MA60)
- Volatility
- Price Change
- Volume Change
- RSI (Relative Strength Index)

## Model
- Random Forest Classifier
- Time-series based train-test split
- Feature scaling using StandardScaler

## Evaluation
- Accuracy ≈ 47%
- Stock market data is highly noisy; accuracy above random baseline is non-trivial
- Performance evaluated using:
  - Classification metrics
  - Feature importance
  - Backtesting trading strategy

## Backtesting Strategy
- Buy when model predicts upward movement
- Sell when model predicts downward movement
- Compared against Buy & Hold strategy

## How to Run
```bash
pip install -r requirements.txt
python stock_prediction.py

