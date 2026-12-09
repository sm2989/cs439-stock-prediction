import os
import pandas as pd
import yfinance as yf
from sqlalchemy import create_engine, text

# configuration
SYMBOLS = ["AAPL", "AMZN", "MSFT", "SPY"]
START_DATE = "2025-12-01" # start of one year window
END_DATE = "2026-12-09"  # end of one year window
DATA_DIR = "data" # folder where to put csvs 
SQL_SCHEMA_PATH = os.path.join("sql", "schema.sql")

# local postgreSQL login 
DB_CONFIG = {
    "user": "postgres",
    "password": "password",
    "host": "localhost",
    "port": "5432",
    "dbname": "stock_predictions",
}

def down_stock_data() -> pd.DataFrame: 
    """downloads 1 year of daily stock records from yf and saves local csvs."""
    os.makedirs(DATA_DIR, exist_ok=True) # makes data folder if doesnt exist
    frames = [] # empty list to hold each stocks table
    for symbol in SYMBOLS: # loop through each one AAPL, AMZN, one by one
        print(f"downloading {symbol}...") # print
        df = yf.download( # get historical data from yf, symbol, first/last date, daily trading bars, adjusts prices from stokc splits
            symbol, start = START_DATE, end = END_DATE, interval = "1d", auto_adjust = True, progress = False,
        )
        # newer versions of yfinance return 2-level columns headers, 1 level
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        df = df.reset_index() # date index into reg column
        df["symbol"] = symbol # add a symbol column matching schema 
        df["date"] = pd.to_datetime(df["Date"]).dt.strftime("%Y-%m-%d") # date text
        
        df = df.rename(
            columns={
                "Open": "open",
                "Close": "close",
                "High": "high",
                "Low": "low",
                "Volume": "volume",
            }
        )
        df = df[["symbol", "date", "open", "close", "high", "low", "volume"]] # keep 7 columns
        csvs_path = os.path.join(DATA_DIR, f"{symbol}.csv") # builds a path eg data/AAPL.csv
        df.to_csv(csvs_path, index=False)            # save csv locally
        frames.append(df)                           # add this stocks df to the list
    return pd.concat(frames, ignore_index=True)     # all four stock tables into a combined table

def load_postgres(df: pd.DataFrame) -> pd.DataFrame:
    """splits datat into 3 postgres tables and joins them back together"""
    # build a postgre sql connection url
    conn_str = (
        f"postgresql+psycopg2://{DB_CONFIG['user']}:{DB_CONFIG['password']}"
        f"@{DB_CONFIG['host']}:{DB_CONFIG['port']}/{DB_CONFIG['dbname']}"
    )
    engine = create_engine(conn_str) # data abse connection engine

    with engine.begin() as conn: # database transaction
        with open(SQL_SCHEMA_PATH, "r") as f: # open sql/schema.sql to read sql commandas
            # split file by semicolons
            statements = [s.strip() for s in f.read().split(";") if s.strip()]

        # run all sytatements except the last one (drops all old tables and creates three new tables)
        for stmt in statements[:-1]:
            conn.execute(text(stmt))
        df[["symbol", "date", "open", "close"]].rename(
            columns={"date": "date_trading", "open": "opening_price", "close": "closing_price"}
        ).to_sql("opening_closing_prices", conn, if_exists="append", index=False)

        df[["symbol", "date", "high", "low"]].rename(
            columns={"date": "date_trading", "high": "highest_price", "low": "lowest_price"}
        ).to_sql("highest_lowest_prices", conn, if_exists="append", index=False)

        df[["symbol", "date", "volume"]].rename(
            columns={"date": "date_trading", "volume": "vol"}
        ).to_sql("trading_volume", conn, if_exists="append", index=False)

        return pd.read_sql(text(statements[-1]), conn)


# This block runs only when you execute 'python src/01_load_db.py' directly
if __name__ == "__main__":
    raw_df = down_stock_data() # download all four stockxs into data

    try:
        # try loading into PostgreSQL and joining the 3 tables via SQL
        integrated_df = load_postgres(raw_df)
        print("loaded and joined via postgreSQL...")
    except Exception:
        # if Postgres isn't installed/running, use Pandas directly (fallback)
        print("postgreSQL not running locally — using pandas fallback (see report).")
        integrated_df = raw_df.sort_values(["symbol", "date"]).reset_index(drop=True)

    out_file = os.path.join(DATA_DIR, "integrated_stocks.csv") # output path for merged dataset
    integrated_df.to_csv(out_file, index=False)     # save merged dataset
    print(f"done! saved {len(integrated_df)} rows to {out_file}") # confirm row count