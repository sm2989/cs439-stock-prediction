import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

INPUT_PATH = os.path.join("data", "processed_stocks.csv")
FIGURES_DIR = os.path.join("outputs", "figures") # the folder needed to hold the charts (5.2)
TABLES_DIR = os.path.join("outputs", "tables") # the folder for the summary table (5.1)
SYMBOLS = ["AAPL", "AMZN", "MSFT", "SPY"]


def summary_table(df: pd.DataFrame) -> pd.DataFrame:
    # makes the descriptive stats in sec 5.1, count, mean, std, min, max, % u pdays
    rows = [] # list to store each summary row

    for symbol in SYMBOLS: # loop thru each symbol
        sub = df[df["symbol"] == symbol] # filter rows from this stovkc
        up_pct = sub["target"].mean() * 100 # percentage of days where target == 1
        
        # record summary stats for close, volume, and daily return
        for col, label in [
            ("close", "Close ($)"),
            ("volume", "Volume"),
            ("daily_return", "Daily Return"),
        ]:
            rows.append(
                {
                    "stock": symbol,
                    "metric": label,
                    "count": int(sub[col].count()),
                    "mean": round(sub[col].mean(), 4),
                    "std": round(sub[col].std(), 4),
                    "min": round(sub[col].min(), 4),
                    "max": round(sub[col].max(), 4),
                    "up Days (%)": round(up_pct, 2),
                }
            )
    summary_df = pd.DataFrame(rows) # list of dicts into a df
    out_csv = os.path.join(TABLES_DIR, "eda_summary_stats.csv")
    summary_df.to_csv(out_csv, index=False) # save table to outputs
    print("--- section 5.1 descriptive statistics ---")
    print(summary_df.to_string(index=False)) # print the table in terminal 
    print(f"\nsaved summary table to {out_csv}\n")
    return summary_df


def plot_closing_prices(df: pd.DataFrame) -> None:
    # closing price over time for all four stocks
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True) # 2x2 grid so diffewrent price scales read clearly
    axes = axes.flatten() 

    for idx, symbol in enumerate(SYMBOLS): # plot each stock in its own subplot
        sub = df[df["symbol"] == symbol]
        axes[idx].plot(sub["date"], sub["close"], linewidth=1.6, color="#1f77b4")
        axes[idx].set_title(f"{symbol} Daily Closing Price")
        axes[idx].set_ylabel("Close Price ($)")
        axes[idx].grid(True, linestyle="--", alpha=0.5)
        axes[idx].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        axes[idx].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("Daily Closing Prices Over Time (Dec 2025 – Dec 2026)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig1_closing_prices.png"), dpi=300)
    plt.close()


def plot_daily_return_histograms(df: pd.DataFrame) -> None:
    # 2 row by 2 column grid of subplots (4 panels total, one per stock)
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    # flatten the 2x2 matrix of axes into a 1d array of length 4 so we can loop with idx 0..3
    axes = axes.flatten()
    # iterate through each symbol along with its subplot index 
    for idx, symbol in enumerate(SYMBOLS):
        # filter the full df fdonw to rows belonging to curr symbol 
        sub = df[df["symbol"] == symbol]
        axes[idx].hist(sub["daily_return"] * 100, bins=25, color="#2ca02c", edgecolor="black", alpha=0.75)
        axes[idx].axvline(0, color="red", linestyle="--", linewidth=1.2)
        axes[idx].set_title(f"{symbol} Daily Return Distribution")
        axes[idx].set_xlabel("Daily Return (%)")
        axes[idx].set_ylabel("Frequency (Trading Days)")
        axes[idx].grid(True, linestyle="--", alpha=0.4)

    fig.suptitle("Distribution of Daily Returns Across Stocks", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig2_daily_return_histograms.png"), dpi=300)
    plt.close()


def plot_trading_volume(df: pd.DataFrame) -> None:
    # 2x2 grid of line charts 
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()
    # loop over each symbol and draw its daily sharevolume over time
    for idx, symbol in enumerate(SYMBOLS):
        sub = df[df["symbol"] == symbol]
        axes[idx].plot(sub["date"], sub["volume"] / 1e6, linewidth=1.2, color="#ff7f0e")
        axes[idx].set_title(f"{symbol} Daily Trading Volume")
        axes[idx].set_ylabel("Volume (Millions of Shares)")
        axes[idx].grid(True, linestyle="--", alpha=0.5)
        axes[idx].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
        axes[idx].xaxis.set_major_formatter(mdates.DateFormatter("%Y-%m"))

    fig.suptitle("Daily Trading Volume Over Time (Dec 2025 – Dec 2026)", fontsize=14, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig3_trading_volume.png"), dpi=300)
    plt.close()


def plot_correlation_heatmap(df: pd.DataFrame) -> None:
    # define the exact list of 5 raw columns, 4 features and 1 target col 
    cols = [
        "open", "high", "low", "close", "volume",
        "daily_return", "daily_price_range", "open_to_close_change", "volume_change",
        "target",
    ]
    # compute the 10x10 pearson correlation amtrix across all selected numeric columns
    corr = df[cols].corr()

    fig, ax = plt.subplots(figsize=(10, 8))
    im = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(np.arange(len(cols)))
    ax.set_yticks(np.arange(len(cols)))
    ax.set_xticklabels(cols, rotation=45, ha="right")
    ax.set_yticklabels(cols)

    for i in range(len(cols)):
        for j in range(len(cols)):
            ax.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center", color="black", fontsize=8)

    ax.set_title("Correlation Heatmap of Features and Next-Day Target", fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig4_correlation_heatmap.png"), dpi=300)
    plt.close()


def plot_up_vs_down_days(df: pd.DataFrame) -> None:
    # how many days each stock went up vs down or unchanged
    up_counts = [int((df[df["symbol"] == s]["target"] == 1).sum()) for s in SYMBOLS]
    down_counts = [int((df[df["symbol"] == s]["target"] == 0).sum()) for s in SYMBOLS]

    x = np.arange(len(SYMBOLS))
    width = 0.35

    fig, ax = plt.subplots(figsize=(8, 5))
    bars_up = ax.bar(x - width / 2, up_counts, width, label="Up Day (1)", color="#2ca02c")
    bars_down = ax.bar(x + width / 2, down_counts, width, label="Down / Unchanged (0)", color="#d62728")

    ax.bar_label(bars_up, padding=3)
    ax.bar_label(bars_down, padding=3)

    ax.set_title("Count of Up vs. Down/Unchanged Trading Days by Stock", fontsize=13, fontweight="bold")
    ax.set_ylabel("Number of Trading Days")
    ax.set_xticks(x)
    ax.set_xticklabels(SYMBOLS)
    ax.set_ylim(0, max(up_counts + down_counts) + 25)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    plt.tight_layout()
    plt.savefig(os.path.join(FIGURES_DIR, "fig5_up_vs_down_days.png"), dpi=300)
    plt.close()


if __name__ == "__main__":
    # ensure both output dir exist
    os.makedirs(FIGURES_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    df = pd.read_csv(INPUT_PATH) # read the cleaned dataset 
    df["date"] = pd.to_datetime(df["date"]) # convert string dates into dt objects

    # generate summary tables and plots
    summary_table(df)
    plot_closing_prices(df)
    plot_daily_return_histograms(df)
    plot_trading_volume(df)
    plot_correlation_heatmap(df)
    plot_up_vs_down_days(df)

    print(f"done -> all 5 EDA charts saved to {FIGURES_DIR}/")