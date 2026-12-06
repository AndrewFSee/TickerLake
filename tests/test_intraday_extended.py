"""Extended-hours pass of the intraday stage: a short list fetched again with pre/post bars.

No network: ``_download`` is replaced by a fake that returns regular-session bars
unless asked for pre/post, and then adds a pre-market, a post-market and an
overnight bar (21:00 ET the evening before, as Nasdaq's 23/5 session trades).
"""

from __future__ import annotations

from datetime import UTC, date, datetime

import pandas as pd
import pytest

from tickerlake.config import Config, Secrets
from tickerlake.fetchers.base import FetchResult
from tickerlake.fetchers.yf_intraday import YFinanceIntradayFetcher
from tickerlake.storage.paths import DatasetPaths
from tickerlake.storage.writer import ParquetWriter

RUN = date(2026, 12, 7)  # a Monday: the first overnight session opened Sunday 21:00 ET
NOW = datetime(2026, 12, 7, 23, tzinfo=UTC)


class _Members:
    def current_members(self):
        return ["AAPL", "XOM"]


def _fetcher(tmp_path, **kwargs):
    paths = DatasetPaths(tmp_path)
    paths.ensure_layout()
    config = Config(
        raw={"intraday": {"interval": "1m", "lookback_days": 5, "throttle_seconds": 0,
                          "extended_hours": {"symbols": ["SPY", "aapl"], "futures": ["ES=F"],
                                             "lookback_days": 7, "backfill_days": 29}}},
        secrets=Secrets(),
        data_root=tmp_path,
        config_path=tmp_path / "config.yaml",
    )
    return YFinanceIntradayFetcher(config, paths, ParquetWriter(), tracker=_Members(), **kwargs)


def _bars(symbols, stamps_et):
    rows = []
    for s in symbols:
        for t in stamps_et:
            ts = pd.Timestamp(t, tz="America/New_York").tz_convert("UTC")
            rows.append({"symbol": s, "datetime": ts, "date": pd.Timestamp(t).date(), "interval": "1m",
                         "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.5, "volume": 10,
                         "source": "yfinance", "ingested_at": NOW})
    return pd.DataFrame(rows)


@pytest.fixture
def calls():
    return []


def _fake_download(calls):
    def download(symbols, start, end, interval, prepost=None):
        calls.append({"symbols": list(symbols), "start": start, "end": end, "prepost": prepost})
        stamps = ["2026-12-07 10:00"]
        if prepost:
            stamps += ["2026-12-06 21:00", "2026-12-07 07:00", "2026-12-07 17:00"]
        return _bars(symbols, stamps)
    return download


def _stored(f):
    files = sorted(f.paths.root.rglob("data.parquet"))
    return pd.concat([pd.read_parquet(p) for p in files], ignore_index=True)


def test_the_short_list_is_fetched_again_with_prepost_and_merged(tmp_path, calls, monkeypatch):
    f = _fetcher(tmp_path)
    monkeypatch.setattr(f, "_download", _fake_download(calls))
    result = FetchResult(stage="intraday")
    f.collect(RUN, result)

    assert result.ok, result.errors
    regular = [c for c in calls if not c["prepost"]]
    extended = [c for c in calls if c["prepost"]]
    assert regular and all(c["symbols"] == ["AAPL", "XOM"] for c in regular)
    assert all(c["symbols"] == ["SPY", "AAPL", "ES=F"] for c in extended)
    # first run: Yahoo's ~30 days, in 7-day requests
    assert extended[0]["start"] == date(2026, 11, 8) and len(extended) == 5

    bars = _stored(f)
    assert not bars.duplicated(["symbol", "datetime"]).any()
    per = bars.groupby("symbol").size()
    assert per["AAPL"] == 4 and per["SPY"] == 4 and per["ES=F"] == 4 and per["XOM"] == 1
    # the overnight bar sits in Sunday's file (New York calendar date), not Monday's
    night = bars[bars["datetime"] == pd.Timestamp("2026-12-07 02:00", tz="UTC")]
    assert set(pd.to_datetime(night["date"]).dt.date) == {date(2026, 12, 6)}

    ext = result.details["extended_hours"]
    assert ext["symbols_with_data"] == 3 and ext["backfill_days"] == 29
    assert ext["bars_outside_regular"] == 9 and ext["bars_20_to_04"] == 3


def test_later_runs_only_look_back_a_week(tmp_path, calls, monkeypatch):
    f = _fetcher(tmp_path)
    monkeypatch.setattr(f, "_download", _fake_download(calls))
    f.collect(RUN, FetchResult(stage="intraday"))
    calls.clear()
    f.collect(RUN, FetchResult(stage="intraday"))
    extended = [c for c in calls if c["prepost"]]
    assert extended[0]["start"] == date(2026, 11, 30) and len(extended) == 2


def test_a_targeted_run_skips_the_extended_pass(tmp_path, calls, monkeypatch):
    f = _fetcher(tmp_path, symbols_override=["MSFT"])
    monkeypatch.setattr(f, "_download", _fake_download(calls))
    result = FetchResult(stage="intraday")
    f.collect(RUN, result)
    assert calls and not any(c["prepost"] for c in calls)
    assert "extended_hours" not in result.details


def test_a_failed_extended_request_is_a_warning_not_a_failure(tmp_path, monkeypatch):
    f = _fetcher(tmp_path)

    def download(symbols, start, end, interval, prepost=None):
        if prepost:
            raise RuntimeError("boom")
        return _bars(symbols, ["2026-12-07 10:00"])

    monkeypatch.setattr(f, "_download", download)
    result = FetchResult(stage="intraday")
    f.collect(RUN, result)
    assert result.ok and any("extended-hours" in w for w in result.warnings)
