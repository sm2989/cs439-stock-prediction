-- delete these tables if they already exist so we can start over without any previous errors
DROP TABLE IF EXISTS opening_closing_prices;
DROP TABLE IF EXISTS highest_lowest_prices;
DROP TABLE IF EXISTS trading_volume;

-- create the first table -> stores opening and closing prices
CREATE TABLE opening_closing_prices (
    symbol VARCHAR(10) NOT NULL, -- name of the stock -> symbol 
    date_trading DATE NOT NULL, -- the date of the trading date
    opening_price NUMERIC(12, 4) NOT NULL,  -- price at the open of the market
    closing_price NUMERIC(12, 4) NOT NULL, -- price at the market closing
    PRIMARY KEY (symbol, date_trading) -- ensures that there is 1 row per stock per day
);

-- creating table to store the daily high and low prices
CREATE TABLE highest_lowest_prices (
    symbol VARCHAR(10) NOT NULL, -- symbol
    date_trading DATE NOT NULL, -- trading day date
    highest_price NUMERIC(12, 4) NOT NULL, -- the days highest price
    lowest_price NUMERIC(12, 4) NOT NULL, -- the days lowest price
    PRIMARY KEY (symbol, date_trading) -- 1 row per stock per day
);

-- creating table to store daily share volume
CREATE TABLE trading_volume (
    symbol VARCHAR(10) NOT NULL, -- symbol (eg AAPL)
    date_trading DATE NOT NULL, -- date
    vol BIGINT NOT NULL, -- total shares traded
    PRIMARY KEY (symbol, date_trading) 
);

-- combining all of the tables back into one datset 
SELECT
    oc.symbol AS "symbol",
    oc.date_trading AS "date",
    oc.opening_price AS "open",
    oc.closing_price AS "close",
    hl.highest_price AS "high",
    hl.lowest_price AS "low",
    tv.vol AS "volume"
FROM opening_closing_prices oc -- start table 1
JOIN highest_lowest_prices hl -- add table 2
    ON oc.symbol = hl.symbol AND oc.date_trading = hl.date_trading
JOIN trading_volume tv -- table 3
    ON oc.symbol = tv.symbol AND oc.date_trading = tv.date_trading
ORDER BY oc.symbol, oc.date_trading;  -- sort