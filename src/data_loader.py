from __future__ import annotations

import argparse
import json
import os
import re
import time
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd
try:
    from dotenv import load_dotenv 
except ImportError:  # pragma: no cover - optional convenience dependency
    def load_dotenv(*_args: object, **_kwargs: object) -> bool:
        return False


load_dotenv(".env.local")


YFINANCE_CHUNK_DAYS = {
    "1m": 7,
    "2m": 60,
    "5m": 60,
    "15m": 60,
    "30m": 60,
    "60m": 730,
    "90m": 60,
    "1h": 730,
}

YFINANCE_REFRESH_OVERLAP = {
    "1m": pd.Timedelta(days=2),
    "2m": pd.Timedelta(days=5),
    "5m": pd.Timedelta(days=5),
    "15m": pd.Timedelta(days=5),
    "30m": pd.Timedelta(days=10),
    "60m": pd.Timedelta(days=30),
    "90m": pd.Timedelta(days=30),
    "1h": pd.Timedelta(days=30),
    "1d": pd.Timedelta(days=30),
    "5d": pd.Timedelta(days=90),
    "1wk": pd.Timedelta(days=180),
    "1mo": pd.Timedelta(days=365),
    "3mo": pd.Timedelta(days=365),
}

ALPHA_INTRADAY_INTERVALS = {
    "1m": "1min",
    "5m": "5min",
    "15m": "15min",
    "30m": "30min",
    "60m": "60min",
}

ALPHA_FUNCTIONS = {
    "1d": "TIME_SERIES_DAILY_ADJUSTED",
    "1wk": "TIME_SERIES_WEEKLY_ADJUSTED",
    "1mo": "TIME_SERIES_MONTHLY_ADJUSTED",
}


@dataclass(slots=True)
class IngestionResult:
    provider: str
    symbol: str
    interval: str
    rows_written: int
    path: Path


class MarketDataIngestor:
    """Download market data into one CSV per ticker/provider/interval.

    Notes:
    - `yfinance` intraday endpoints are chunked into smaller windows because Yahoo
      rejects large intraday requests.
    - Alpha Vantage defaults to `compact`, which returns 100 bars. This class uses
      `outputsize=full` and, for intraday data, iterates month-by-month when a
      historical date range is requested.
    """

    def __init__(
        self,
        data_dir: str | Path = "data",
        alpha_vantage_api_key: str | None = None,
        alpha_vantage_calls_per_minute: int = 5,
    ) -> None:
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.alpha_vantage_api_key = (
            alpha_vantage_api_key or os.getenv("ALPHA_VANTAGE_API_KEY")
        )
        self.alpha_vantage_calls_per_minute = alpha_vantage_calls_per_minute
        self._alpha_request_times: deque[float] = deque()

    def ingest(
        self,
        symbol: str,
        provider: str = "both",
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        overwrite: bool = False,
        prepost: bool = False,
    ) -> list[IngestionResult]:
        providers = self._normalize_providers(provider)
        results: list[IngestionResult] = []

        for selected_provider in providers:
            target_path = self._csv_path(
                symbol=symbol,
                provider=selected_provider,
                interval=interval,
            )

            existing = (
                self._read_existing_csv(target_path) if target_path.exists() and not overwrite else pd.DataFrame()
            )
            effective_start = self._resolve_incremental_start(
                interval=interval,
                requested_start=start,
                existing=existing,
            )

            if selected_provider == "yfinance":
                fresh = self.fetch_yfinance(
                    symbol=symbol,
                    interval=interval,
                    start=effective_start,
                    end=end,
                    prepost=prepost,
                )
            else:
                fresh = self.fetch_alpha_vantage(
                    symbol=symbol,
                    interval=interval,
                    start=effective_start,
                    end=end,
                )

            merged = self._merge_frames(existing, fresh)
            if merged.empty:
                raise ValueError(
                    f"No data returned for symbol={symbol!r}, provider={selected_provider!r}, interval={interval!r}."
                )

            merged.to_csv(target_path, index=False)
            results.append(
                IngestionResult(
                    provider=selected_provider,
                    symbol=symbol,
                    interval=interval,
                    rows_written=len(merged),
                    path=target_path,
                )
            )

        return results

    def fetch_yfinance(
        self,
        symbol: str,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        prepost: bool = False,
    ) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as exc:  # pragma: no cover - depends on local env
            raise ImportError(
                "yfinance is required for Yahoo Finance ingestion. Install it with `pip install yfinance`."
            ) from exc

        ticker = yf.Ticker(symbol)
        end_ts = self._coerce_timestamp(end) or self._utc_now_naive()

        if interval in YFINANCE_CHUNK_DAYS:
            start_ts = self._coerce_timestamp(start)
            if start_ts is None:
                start_ts = end_ts - YFINANCE_REFRESH_OVERLAP.get(
                    interval, pd.Timedelta(days=30)
                )

            windows = list(
                self._date_windows(
                    start=start_ts,
                    end=end_ts,
                    window_days=YFINANCE_CHUNK_DAYS[interval],
                )
            )

            frames = []
            for window_start, window_end in windows:
                frame = ticker.history(
                    start=window_start,
                    end=window_end,
                    interval=interval,
                    auto_adjust=False,
                    actions=True,
                    prepost=prepost,
                    repair=True,
                    raise_errors=False,
                )
                normalized = self._normalize_yfinance_frame(
                    frame=frame,
                    symbol=symbol,
                    interval=interval,
                )
                if not normalized.empty:
                    frames.append(normalized)

            return self._merge_frames(*frames)

        history_kwargs: dict[str, object] = {
            "interval": interval,
            "auto_adjust": False,
            "actions": True,
            "prepost": prepost,
            "repair": True,
            "raise_errors": False,
        }

        if start:
            history_kwargs["start"] = self._coerce_timestamp(start)
        if end:
            history_kwargs["end"] = end_ts
        if not start and not end:
            history_kwargs["period"] = "max"

        frame = ticker.history(**history_kwargs)
        return self._normalize_yfinance_frame(
            frame=frame,
            symbol=symbol,
            interval=interval,
        )

    def fetch_alpha_vantage(
        self,
        symbol: str,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
    ) -> pd.DataFrame:
        if not self.alpha_vantage_api_key:
            raise ValueError(
                "Missing Alpha Vantage API key. Set ALPHA_VANTAGE_API_KEY in .env.local or your environment."
            )

        start_ts = self._coerce_timestamp(start)
        end_ts = self._coerce_timestamp(end) or self._utc_now_naive()

        if interval in ALPHA_INTRADAY_INTERVALS:
            return self._fetch_alpha_vantage_intraday(
                symbol=symbol,
                interval=interval,
                start=start_ts,
                end=end_ts,
            )

        function = ALPHA_FUNCTIONS.get(interval)
        if not function:
            allowed = ", ".join(sorted(set(ALPHA_FUNCTIONS) | set(ALPHA_INTRADAY_INTERVALS)))
            raise ValueError(
                f"Unsupported Alpha Vantage interval {interval!r}. Supported intervals: {allowed}."
            )

        params = {
            "function": function,
            "symbol": symbol,
            "apikey": self.alpha_vantage_api_key,
            "datatype": "json",
        }
        if interval == "1d":
            params["outputsize"] = "full"

        payload = self._alpha_request(params)
        return self._normalize_alpha_vantage_frame(
            payload=payload,
            symbol=symbol,
            provider_interval=interval,
            start=start_ts,
            end=end_ts,
        )

    def _fetch_alpha_vantage_intraday(
        self,
        symbol: str,
        interval: str,
        start: pd.Timestamp | None,
        end: pd.Timestamp,
    ) -> pd.DataFrame:
        alpha_interval = ALPHA_INTRADAY_INTERVALS[interval]

        if start is None:
            payload = self._alpha_request(
                {
                    "function": "TIME_SERIES_INTRADAY",
                    "symbol": symbol,
                    "interval": alpha_interval,
                    "outputsize": "full",
                    "adjusted": "true",
                    "extended_hours": "true",
                    "apikey": self.alpha_vantage_api_key,
                    "datatype": "json",
                }
            )
            return self._normalize_alpha_vantage_frame(
                payload=payload,
                symbol=symbol,
                provider_interval=interval,
                start=None,
                end=end,
            )

        frames = []
        for month_start in self._month_starts(start=start, end=end):
            payload = self._alpha_request(
                {
                    "function": "TIME_SERIES_INTRADAY",
                    "symbol": symbol,
                    "interval": alpha_interval,
                    "month": month_start.strftime("%Y-%m"),
                    "outputsize": "full",
                    "adjusted": "true",
                    "extended_hours": "true",
                    "apikey": self.alpha_vantage_api_key,
                    "datatype": "json",
                }
            )
            frame = self._normalize_alpha_vantage_frame(
                payload=payload,
                symbol=symbol,
                provider_interval=interval,
                start=start,
                end=end,
            )
            if not frame.empty:
                frames.append(frame)

        return self._merge_frames(*frames)

    def _alpha_request(
        self,
        params: dict[str, str],
        max_attempts: int = 5,
    ) -> dict[str, object]:
        url = f"https://www.alphavantage.co/query?{urlencode(params)}"

        for attempt in range(1, max_attempts + 1):
            self._respect_alpha_rate_limit()
            with urlopen(url, timeout=30) as response:
                payload = json.loads(response.read().decode("utf-8"))

            if "Note" in payload:
                if attempt == max_attempts:
                    raise RuntimeError(payload["Note"])
                time.sleep(15)
                continue

            if "Information" in payload and not self._contains_time_series(payload):
                if attempt == max_attempts:
                    raise RuntimeError(str(payload["Information"]))
                time.sleep(5)
                continue

            if "Error Message" in payload:
                raise ValueError(str(payload["Error Message"]))

            return payload

        raise RuntimeError("Alpha Vantage request failed after retrying.")

    def _respect_alpha_rate_limit(self) -> None:
        while len(self._alpha_request_times) >= self.alpha_vantage_calls_per_minute:
            elapsed = time.time() - self._alpha_request_times[0]
            if elapsed >= 60:
                self._alpha_request_times.popleft()
                continue
            time.sleep(60 - elapsed + 0.25)

        self._alpha_request_times.append(time.time())

    def _normalize_yfinance_frame(
        self,
        frame: pd.DataFrame,
        symbol: str,
        interval: str,
    ) -> pd.DataFrame:
        if frame.empty:
            return self._empty_market_frame()

        result = frame.copy()
        result.index = self._strip_timezone(result.index)
        result = result.reset_index()
        if "Date" in result.columns:
            result = result.rename(columns={"Date": "timestamp"})
        elif "Datetime" in result.columns:
            result = result.rename(columns={"Datetime": "timestamp"})
        else:
            result = result.rename(columns={result.columns[0]: "timestamp"})

        if isinstance(result.columns, pd.MultiIndex):
            result.columns = [
                "_".join(str(part) for part in column if part) for column in result.columns
            ]

        result.columns = [self._normalize_column_name(name) for name in result.columns]
        result["provider"] = "yfinance"
        result["symbol"] = symbol
        result["interval"] = interval
        return self._finalize_frame(result)

    def _normalize_alpha_vantage_frame(
        self,
        payload: dict[str, object],
        symbol: str,
        provider_interval: str,
        start: pd.Timestamp | None,
        end: pd.Timestamp | None,
    ) -> pd.DataFrame:
        series_key = next(
            (key for key in payload if key.lower().startswith("time series")),
            None,
        )
        if not series_key:
            return self._empty_market_frame()

        raw_series = payload[series_key]
        if not isinstance(raw_series, dict) or not raw_series:
            return self._empty_market_frame()

        frame = pd.DataFrame.from_dict(raw_series, orient="index")
        frame.index = pd.to_datetime(frame.index)
        frame.index.name = "timestamp"
        frame = frame.reset_index()
        frame.columns = [self._normalize_column_name(name) for name in frame.columns]
        frame["provider"] = "alpha_vantage"
        frame["symbol"] = symbol
        frame["interval"] = provider_interval

        normalized = self._finalize_frame(frame)
        if start is not None:
            normalized = normalized[normalized["timestamp"] >= start]
        if end is not None:
            normalized = normalized[normalized["timestamp"] <= end]
        return normalized.reset_index(drop=True)

    def _finalize_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        result = frame.copy()
        result["timestamp"] = self._strip_timezone(result["timestamp"])

        numeric_columns = [
            column
            for column in result.columns
            if column not in {"timestamp", "provider", "symbol", "interval"}
        ]
        for column in numeric_columns:
            result[column] = pd.to_numeric(result[column], errors="coerce")

        return (
            result.sort_values("timestamp")
            .drop_duplicates(subset=["timestamp"], keep="last")
            .reset_index(drop=True)
        )

    def _merge_frames(self, *frames: pd.DataFrame) -> pd.DataFrame:
        usable = [frame for frame in frames if frame is not None and not frame.empty]
        if not usable:
            return self._empty_market_frame()

        merged = pd.concat(usable, ignore_index=True)
        return self._finalize_frame(merged)

    def _read_existing_csv(self, path: Path) -> pd.DataFrame:
        frame = pd.read_csv(path)
        if frame.empty:
            return self._empty_market_frame()
        frame["timestamp"] = pd.to_datetime(frame["timestamp"])
        return self._finalize_frame(frame)

    def _resolve_incremental_start(
        self,
        interval: str,
        requested_start: str | None,
        existing: pd.DataFrame,
    ) -> str | None:
        if requested_start:
            return requested_start

        if existing.empty:
            return None

        overlap = YFINANCE_REFRESH_OVERLAP.get(interval, pd.Timedelta(days=30))
        last_timestamp = pd.to_datetime(existing["timestamp"]).max()
        return (last_timestamp - overlap).strftime("%Y-%m-%d %H:%M:%S")

    def _date_windows(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
        window_days: int,
    ) -> Iterable[tuple[pd.Timestamp, pd.Timestamp]]:
        cursor = start
        delta = pd.Timedelta(days=window_days)
        while cursor < end:
            window_end = min(cursor + delta, end)
            yield cursor, window_end
            cursor = window_end

    def _month_starts(
        self,
        start: pd.Timestamp,
        end: pd.Timestamp,
    ) -> Iterable[pd.Timestamp]:
        cursor = start.to_period("M").to_timestamp()
        last = end.to_period("M").to_timestamp()
        while cursor <= last:
            yield cursor
            cursor = cursor + pd.offsets.MonthBegin(1)

    def _csv_path(self, symbol: str, provider: str, interval: str) -> Path:
        safe_symbol = re.sub(r"[^A-Za-z0-9._-]+", "_", symbol).strip("_")
        safe_interval = interval.replace("/", "_")
        filename = f"{safe_symbol}_{provider}_{safe_interval}.csv"
        return self.data_dir / filename

    def _normalize_providers(self, provider: str) -> list[str]:
        normalized = provider.strip().lower()
        if normalized == "both":
            return ["yfinance", "alpha_vantage"]
        if normalized in {"yfinance", "alpha_vantage"}:
            return [normalized]
        raise ValueError("provider must be one of: yfinance, alpha_vantage, both")

    def _coerce_timestamp(self, value: str | pd.Timestamp | None) -> pd.Timestamp | None:
        if value is None:
            return None
        timestamp = pd.Timestamp(value)
        return self._strip_timezone(timestamp)

    def _strip_timezone(
        self,
        value: pd.Timestamp | pd.Series | pd.Index,
    ) -> pd.Timestamp | pd.Series | pd.Index:
        if isinstance(value, pd.Timestamp):
            if value.tzinfo is None:
                return value
            return value.tz_convert(None)

        converted = pd.to_datetime(value)
        if isinstance(converted, pd.Series):
            if converted.dt.tz is None:
                return converted
            return converted.dt.tz_convert(None)

        if getattr(converted, "tz", None) is None:
            return converted
        return converted.tz_convert(None)

    def _utc_now_naive(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC").tz_convert(None)

    def _contains_time_series(self, payload: dict[str, object]) -> bool:
        return any(key.lower().startswith("time series") for key in payload)

    def _normalize_column_name(self, name: object) -> str:
        cleaned = str(name).strip().lower()
        cleaned = re.sub(r"^\d+\.\s*", "", cleaned)
        cleaned = cleaned.replace("adj close", "adjusted_close")
        cleaned = cleaned.replace("adjusted close", "adjusted_close")
        cleaned = cleaned.replace("stock splits", "stock_splits")
        cleaned = cleaned.replace("capital gains", "capital_gains")
        cleaned = cleaned.replace("dividend amount", "dividend_amount")
        cleaned = cleaned.replace("split coefficient", "split_coefficient")
        cleaned = cleaned.replace(" ", "_")
        cleaned = re.sub(r"[^a-z0-9_]+", "_", cleaned)
        cleaned = re.sub(r"_+", "_", cleaned)
        return cleaned.strip("_")

    def _empty_market_frame(self) -> pd.DataFrame:
        return pd.DataFrame(columns=["timestamp", "provider", "symbol", "interval"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download market data from yfinance and Alpha Vantage into CSV files."
    )
    parser.add_argument("--symbol", required=True, help="Ticker symbol, e.g. AAPL or RELIANCE.BSE")
    parser.add_argument(
        "--provider",
        default="both",
        choices=["yfinance", "alpha_vantage", "both"],
        help="Data provider to use.",
    )
    parser.add_argument(
        "--interval",
        default="1d",
        help="Interval such as 1m, 5m, 15m, 30m, 60m, 1d, 1wk, or 1mo.",
    )
    parser.add_argument("--start", help="Optional start timestamp, e.g. 2020-01-01")
    parser.add_argument("--end", help="Optional end timestamp, e.g. 2024-12-31")
    parser.add_argument(
        "--data-dir",
        default="data",
        help="Directory where CSV files will be written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace the existing CSV instead of incrementally merging.",
    )
    parser.add_argument(
        "--prepost",
        action="store_true",
        help="Include pre/post market data for yfinance intraday downloads.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    ingestor = MarketDataIngestor(data_dir=args.data_dir)
    results = ingestor.ingest(
        symbol=args.symbol,
        provider=args.provider,
        interval=args.interval,
        start=args.start,
        end=args.end,
        overwrite=args.overwrite,
        prepost=args.prepost,
    )

    for result in results:
        print(
            f"{result.provider}: wrote {result.rows_written} rows for "
            f"{result.symbol} ({result.interval}) to {result.path}"
        )


if __name__ == "__main__":
    main()
