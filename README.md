# 📈 Stock Market Price Prediction using DNN and NeuralProphet

This repository contains a hybrid machine learning pipeline designed to predict the next-day closing price of Reliance Industries (`RELIANCE.NS`). It combines traditional time-series forecasting via **NeuralProphet** with a custom **Deep Neural Network (DNN)** built in PyTorch to capture complex, non-linear market patterns.

---

## 📌 Overview

Predicting stock market movements is notoriously difficult due to market volatility and non-linear dependencies. This project addresses this by:
1. Extracting 5 years of historical stock data.
2. Engineering 19 robust technical and momentum indicators.
3. Training a **NeuralProphet** model to extract temporal and autoregressive patterns as an additional feature.
4. Feeding the combined feature set into a **PyTorch Deep Neural Network** to output the final next-day price prediction.

## 🚀 Key Features

*   **Automated Data Pipeline:** Fetches daily stock data directly using `yfinance`.
*   **Extensive Feature Engineering:** Calculates momentum, volatility, and trend indicators including:
    *   Simple & Exponential Moving Averages (SMA/EMA)
    *   Relative Strength Index (RSI - 14)
    *   MACD & MACD Histogram
    *   Bollinger Bands & 20-day Volatility
*   **Hybrid Modeling Approach:** Uses NeuralProphet's `yhat1` predictions as an engineered feature to give the DNN a strong time-series baseline.
*   **Custom DNN Architecture:** Implements a robust PyTorch neural network featuring Batch Normalization and Dropout layers to prevent overfitting.
*   **Target Scaling:** Utilizes independent `StandardScaler` transformations for both features and target variables to stabilize gradient descent.
