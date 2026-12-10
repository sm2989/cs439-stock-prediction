#CS 439 - Introduction to Data Science
Rutgers University | Fall 2026

Group Members: Alan Tang, Megan Carreiro, Seifeddine Maarouf

#Can We Predict if a Stock Will Go Up or Down?

## 1. Project Overview

The purpose of this project is to determine whether historical stock prices and trading volume can be used to predict whether a stock's closing price will increase on the following trading day.

We use Logistic Regression and Decision Trees and compare their performance against two baseline models.

## 2. Data Source

Historical daily trading data is downloaded automatically from Yahoo Finance using 'yfinance'.
- Apple (AAPL)
- Amazon (AMZN)
- Microsoft (MSFT)
- SPFR S&P 500 ETF (SPY)
- Start Date: December 1, 2025
- End date: December 9, 2026

Attributes include symbol, date, open, close, high, low, and volume.

## 3. Installation

Install the required libraries:
'''bash
pip install pandas numpy matplotlib scikit-learn yfinance sqlalchemy psycopg2-binary
```

## 4. How to Run
Run these in order from the main project folder:
'''bash
python src/01_load_db.py
python src/02_preprocess.py
python src/03_eda.py
python src/04_models.py
```
