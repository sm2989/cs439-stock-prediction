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
'''
  
## 4. How to Run

Run these in order from the main project folder:
'''bash
python src/01_load_db.py
python src/02_preprocess.py
python src/03_eda.py
python src/04_models.py
''' 
## What the Code Does

1. Downloads stock data and combines into one CSV file.
2. Cleans data and creates 4 new features: daily return, daily price range, open-to-close change, and volume change.
3. Creates summary statistics and 5 graphs.
4. Trains and tests the models using 80/20 chronological split
5. Compares the models using accuracy, precision, recall, and F1-score.

The target is 1 if the next closing price increase and 0 if it decreases or stays the same.

## Results

Graphs and results are saved in 'outputs/figures/'.

After running all four Python scripts, the program will
automatically create an outputs folder containing graphs,
summary statistics, and machine learning results.

These files are generated when the code runs and are not
included in the original repository.

## Limitations

The project uses about one year of data and does not include news or economic events. A one-row gap at training and validation boundaries is recommended because the target uses the next day's price. The confusion matrices compare models using test F1-scores. In addition, predicting if a stock will increase or decrease does not guarantee a profitable investment for traders.


## Data Source
Yahoo Finance: https://finance.yahoo.com/

