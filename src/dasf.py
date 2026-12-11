import pandas as pd
import yfinance as yf
from alpha_vantage.timeseries import TimeSeries
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv("../.env.local")


class DataLoader:
    def __init__(self, cache_dir: str = "outputs/data/")
    
    def fetch(self, ticker: str, start: str, end: str) -> pd.DataFrame
    # hits yfinance, returns raw OHLCV
        stock = yf.Ticker(ticker)
        return 

    
    def validate(self, df: pd.DataFrame) -> pd.DataFrame
    # checks schema, nulls, H >= L, date continuity
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame
    # types, DatetimeIndex, sort, rename cols to lowercase
    
    def save(self, df: pd.DataFrame, ticker: str) -> None
    # writes to cache_dir/{ticker}.csv
    
    def load(self, ticker: str) -> pd.DataFrame | None
    # reads cache if exists, else returns None
    
    def get(self, ticker: str, start: str, end: str) -> pd.DataFrame
    # the ONE method you call: load → fetch+validate+transform+save


class FinancialDataset:
    def __init__(self) -> None:
        self.alpha_api = os.getenv("ALPHA_VANTAGE_API_KEY")
        self.data_dir = Path("../Data")
        self.data_dir.mkdir(exist_ok=True)

    




