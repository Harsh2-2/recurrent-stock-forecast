import yfinance as yf 
import pandas as pd


def load_data(ticker='AAPL',start_date="2020-01-27",end_date="2025-01-01"):
    print(f"Downloading data for {ticker} from {start_date} to {end_date}...")
    df = yf.download(ticker, start=start_date, end=end_date)
    if df.empty:
        raise ValueError("no data found for the given parameter.")
    return df
if __name__ == "__main__":
    data = load_data("AAPL", "2020-01-27", "2025-01-01")
    print(data.head())