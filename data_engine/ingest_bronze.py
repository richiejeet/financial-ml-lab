# data_engine/ingest_bronze.py
"""
BRONZE LAYER — raw, immutable market-data dumps.

Contract for this file (Medallion / Bronze):
  * RAW      -> store the frame exactly as yfinance hands it back. No renaming,
                no type-coercion, no sorting, no dedup. That work belongs in Silver.
  * IMMUTABLE-> every fetch writes a NEW timestamped Parquet file. We never
                overwrite or merge into an existing file. Re-running tomorrow
                creates a new dump; today's dump stays byte-for-byte intact.
                This is what makes downstream layers reproducible without
                re-hitting the API.
  * POLARS   -> we convert pandas -> Polars only at the write boundary and call
                write_parquet(). Bronze does almost no compute; the Polars payoff
                is really in Silver/Gold.

Idempotency here is intentionally NOT handled by merging data (that was the old
Silver-style approach). A SQLite manifest ("what have I already pulled?") will
sit on top of this later. For now: dump-what-you-get, immutably.
"""
from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Sequence

import pandas as pd  # yfinance returns pandas; we only touch it to convert -> Polars
import polars as pl

# --- Default training basket -------------------------------------------------
# Liquid, regime-diverse names so the model trains on cross-sectional rows across
# multiple sectors + market conditions, not one asset's single history.
#   Broad/large-cap: SPY QQQ AAPL MSFT NVDA AMZN GOOGL
#   Financials:      JPM  + XLF (sector ETF)
#   Energy:          XLE (sector ETF)
DEFAULT_BASKET: list[str] = [
    "SPY", "QQQ", "AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "JPM", "XLF", "XLE",
]

# --- yfinance history limits ---------------------
# Yahoo refuses a single request wider than this per interval, so intraday pulls
# must be sliced into windows. Daily/weekly/monthly are NOT here -> one request,
# period="max" gives the full history in a single shot.
YFINANCE_CHUNK_DAYS: dict[str, int] = {
    "1m": 7,
    "2m": 60,
    "5m": 60,
    "15m": 60,
    "30m": 60,
    "60m": 730,
    "90m": 60,
    "1h": 730,
}


@dataclass(slots=True)
class IngestionResult:
    """One immutable dump's outcome (what got written, where)."""
    symbol: str
    interval: str
    rows_written: int
    path: Path


class YahooBronzeIngestor:
    """
    Fetch raw market data from yfinance and dump it immutably as Parquet.

    Renamed from the old `YahooDataIngestor`: this class keeps ONLY the fetch
    spine (how to pull without erroring) and drops all the clean/merge/dedup
    logic, which was Silver work living under a Bronze name.
    """

    def __init__(self, root: str | Path = "data/bronze") -> None:
        # `root` is relative to the current working directory. Run the CLI from
        # the repo root -> "data/bronze". From notebooks/ you'd pass "../data/bronze".
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    # -- path layout ----------------------------------------------------------
    def _dump_path(self, symbol: str, interval: str) -> Path:
        # Partition by symbol/interval so dumps stay organised, and stamp each
        # file with the UTC fetch time so runs never collide -> immutability.
        #   data/bronze/AAPL/1d/20260703T091500Z.parquet
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out = self.root / symbol / interval / f"{stamp}.parquet"
        out.parent.mkdir(parents=True, exist_ok=True)
        return out

    # -- tiny time utils (REUSED) --------------------------------------------
    def _coerce_ts(self, value: str | pd.Timestamp | None) -> pd.Timestamp | None:
        # Only needed for intraday window math below; daily passes start/end straight through.
        return None if value is None else pd.Timestamp(value)

    def _utc_now(self) -> pd.Timestamp:
        return pd.Timestamp.now(tz="UTC").tz_convert(None)

    # -- window generator for intraday (REUSED) ------------------------------
    def _date_windows(self, start: pd.Timestamp, end: pd.Timestamp, window_days: int):
        # Walk [start, end] in <=window_days slices so each request stays under
        # Yahoo's per-interval limit. Adjacent windows may share a boundary bar;
        # we deliberately DON'T dedup that here (raw contract) — Silver dedups.
        cursor = start
        step = pd.Timedelta(days=window_days)
        while cursor < end:
            window_end = min(cursor + step, end)
            yield cursor, window_end
            cursor = window_end

    # -- fetch spine ----------------------------------------------------------
    def fetch(
        self,
        symbol: str,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        prepost: bool = False,
    ) -> pd.DataFrame:
        """Return the RAW yfinance frame (no cleaning). Raises on rate-limit."""
        import yfinance as yf  # lazy: importing this module shouldn't require yfinance

        ticker = yf.Ticker(symbol)

        # NOTE: raise_errors=True is deliberate. The old code used False, which
        # silently returns an empty frame on a 429 — that would hide rate limits
        # from our retry logic. We WANT the exception so backoff can catch it.
        common = dict(
            interval=interval, auto_adjust=False, actions=True,
            prepost=prepost, repair=False, raise_errors=True,
        )

        # --- Intraday path: must be chunked -----------------------------------
        if interval in YFINANCE_CHUNK_DAYS:
            end_ts = self._coerce_ts(end) or self._utc_now()
            # Default lookback = the widest window Yahoo allows for this interval.
            start_ts = self._coerce_ts(start) or (
                end_ts - pd.Timedelta(days=YFINANCE_CHUNK_DAYS[interval])
            )
            frames: list[pd.DataFrame] = []
            for w_start, w_end in self._date_windows(start_ts, end_ts, YFINANCE_CHUNK_DAYS[interval]):
                part = ticker.history(start=w_start, end=w_end, **common)
                if not part.empty:
                    frames.append(part)
            # Stitch the request-windows back together. This is NOT cleaning —
            # it's just reassembling the series Yahoo would've sent in one call.
            return pd.concat(frames) if frames else pd.DataFrame()

        # --- Daily / weekly / monthly path: one request -----------------------
        # No start/end given -> pull EVERYTHING (period="max"): as much history
        # as Yahoo will serve, which for daily is decades. That regime diversity
        # is what the model needs.
        kwargs = dict(common)
        if start:
            kwargs["start"] = start
        if end:
            kwargs["end"] = end
        if not start and not end:
            kwargs["period"] = "max"
        return ticker.history(**kwargs)

    # -- one immutable dump ---------------------------------------------------
    def dump(
        self,
        symbol: str,
        interval: str = "1d",
        start: str | None = None,
        end: str | None = None,
        prepost: bool = False,
    ) -> IngestionResult:
        """Fetch raw -> write ONE new timestamped Parquet. Never overwrites."""
        frame = self.fetch(symbol, interval, start=start, end=end, prepost=prepost)
        if frame.empty:
            raise ValueError(f"No data returned for {symbol!r} @ {interval!r}.")

        # The ONLY unavoidable structural touch: Parquet has no index, so move
        # yfinance's DatetimeIndex ("Date"/"Datetime") into a real column.
        # Column names + tz-aware timestamps are otherwise kept RAW.
        pl_df = pl.from_pandas(frame.reset_index())

        out = self._dump_path(symbol, interval)
        pl_df.write_parquet(out)
        return IngestionResult(symbol, interval, pl_df.height, out)


def _is_rate_limit(exc: Exception) -> bool:
    # yfinance raises YFRateLimitError, but we string-match too so we don't hard
    # depend on its exception module path (it moves between versions).
    text = f"{type(exc).__name__} {exc}".lower()
    return "ratelimit" in text or "rate limit" in text or "too many requests" in text or "429" in text


def fetch_to_bronze(
    tickers: Sequence[str] = DEFAULT_BASKET,
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    root: str | Path = "data/bronze",
    throttle: float = 2.0,        # polite pause between symbols (seconds)
    max_retries: int = 4,         # attempts per symbol before giving up
    backoff_base: float = 5.0,    # first backoff; doubles each retry
) -> list[IngestionResult]:
    """
    Batch-dump a basket into Bronze, sequentially + throttled so we don't trip
    Yahoo's 429 rate limiter. Each symbol is one immutable Parquet dump.

    Sequential (not parallel) is intentional: daily period="max" is one request
    per symbol, so the bottleneck is the rate limiter, not our CPU. Hammering in
    parallel just gets us blocked.
    """
    ingestor = YahooBronzeIngestor(root)
    results: list[IngestionResult] = []
    failures: list[tuple[str, str]] = []

    for i, symbol in enumerate(tickers):
        for attempt in range(1, max_retries + 1):
            try:
                res = ingestor.dump(symbol, interval, start=start, end=end)
                results.append(res)
                print(f"  OK   {symbol:<6} {res.rows_written:>6} rows -> {res.path}")
                break
            except Exception as exc:  # noqa: BLE001 — driver must survive any one symbol
                # Rate-limited? wait and retry with exponential backoff.
                if _is_rate_limit(exc) and attempt < max_retries:
                    wait = backoff_base * (2 ** (attempt - 1))
                    print(f"  WAIT {symbol:<6} 429 (try {attempt}/{max_retries}), backoff {wait:.0f}s")
                    time.sleep(wait)
                    continue
                # Any other error, or retries exhausted: record and move on.
                failures.append((symbol, f"{type(exc).__name__}: {exc}"))
                print(f"  FAIL {symbol:<6} {type(exc).__name__}: {exc}")
                break

        # Polite gap before the next symbol (skip after the last one).
        if i < len(tickers) - 1:
            time.sleep(throttle)

    print(f"\nDone. {len(results)}/{len(tickers)} dumped, {len(failures)} failed.")
    for sym, why in failures:
        print(f"  - {sym}: {why}")
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Dump raw Yahoo market data into the Bronze layer.")
    # No --tickers given -> whole DEFAULT_BASKET. Pass symbols to override.
    parser.add_argument("--tickers", nargs="+", default=None, help="Symbols (default: full basket)")
    parser.add_argument("--interval", default="1d", help="1d/1wk/1mo or intraday 1m/5m/1h ...")
    parser.add_argument("--start", default=None, help="YYYY-MM-DD (omit for period=max on daily)")
    parser.add_argument("--end", default=None, help="YYYY-MM-DD")
    parser.add_argument("--root", default="data/bronze", help="Bronze output dir")
    parser.add_argument("--throttle", type=float, default=2.0, help="Seconds between symbols")
    args = parser.parse_args()

    fetch_to_bronze(
        tickers=args.tickers or DEFAULT_BASKET,
        interval=args.interval,
        start=args.start,
        end=args.end,
        root=args.root,
        throttle=args.throttle,
    )


if __name__ == "__main__":
    main()
