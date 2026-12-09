import os
import numpy as np
import pandas as pd

# file paths
INPUT_PATH = os.path.join("data", "integrated_stocks.csv") # this is the output from 01
OUTPUT_PATH = os.path.join("data", "processed_stocks.csv")

def clean(df: pd.DataFrame) -> pd.DataFrame:
    """clean raw stock data, section 4.2 and creates the binary target"""
    # standardize data format and sort chronologically per stock 
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["symbol", "date"]).reset_index(drop=True)
    # remove any duplicates (symbol, date) rows, or missing/zero-vol rows 
    before_rows = len(df)
    df = df.drop_duplicates(subset=["symbol", "date"])
    df = df.dropna(subset=["open", "close", "high", "low", "volume"])
    df = df[df["volume"] > 0].reset_index(drop=True)
    print(f"clean check: {before_rows} -> {len(df)} valid rows (0 duplicates/missing).")
    grouped = df.groupby("symbol", group_keys=False)

    # daily return = (close_t - close_{t-1}) / close_{t-1}
    df["daily_return"] = grouped["close"].pct_change()
    # daily price range = (high_t - low_t) / close_t
    df["daily_price_range"] = (df["high"] - df["low"]) / df["close"]
    # open-to-close change = (close_t - open_t) / open_t
    df["open_to_close_change"] = (df["close"] - df["open"]) / df["open"]
    # volume change = (volume_t - volume_{t-1}) / volume_{t-1}
    df["volume_change"] = grouped["volume"].pct_change()

    # binary target variable
    # shift close back by 1 data to peek at tomorrows close for labelking
    next_close = grouped["close"].shift(-1)
    # 1 if tomorrow's close > today's close, 0 if lower or unchanged
    df["target"] = (next_close > df["close"]).astype(int)

    # drop rows with missing features or missing target 
    df = df[next_close.notna()].copy() # drop last trading day of each stock (unknown tomorrow)
    df = df.replace([np.inf, -np.inf], np.nan) # guard against any division-by-zero edge cases
    df = df.dropna().reset_index(drop=True) # drop first trading day of each stock (no yesterday)

    # format date back to clean yyyy-mm-dd text for saving
    df["date"] = df["date"].dt.strftime("%Y-%m-%d")
    return df

if __name__ == "__main__":
    raw_df = pd.read_csv(INPUT_PATH) # load the merged dataset
    processed_df = clean(raw_df) # run cleaning, feature engineering, and target shift

    processed_df.to_csv(OUTPUT_PATH, index=False)  # save processed dataset
    print(f"Done! Saved {len(processed_df)} usable rows to {OUTPUT_PATH}")
    print("\nRows per stock after dropping first & last trading day:")
    print(processed_df["symbol"].value_counts().sort_index())