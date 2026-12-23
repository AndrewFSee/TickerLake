"""Publish sector-level analyst readings from the lake into the Dashboard Hub (market-compass).

The hub's ``run_jobs.py`` runs this with *this* project's venv and puts the hub folder on
``PYTHONPATH`` so ``from core import store`` resolves to the hub's storage module. It reads
the lake only (the daily ``analyst`` stage does the fetching), so ``--demo`` changes nothing.

Tables written to ``<HUB_DATA_DIR>/revisions/``, by GICS sector of current S&P 500 members:

* ``sector_revisions``  latest snapshot: median 30/90-day change in next fiscal year's EPS
                        estimate, analysts' up-vs-down revision balance, and rating actions
                        (upgrades, downgrades, target raises/cuts) over the last 30 days
* ``revisions_history`` the same revision readings for every stored snapshot date
* ``revisions_names``   each member's revisions, for the hub's drill-down
* ``forward``           per snapshot: bottom-up forward (next 12 months) P/E and EPS of the index and
                        the cap-weighted 30/90-day revision (``tickerlake.analytics.forward_eps``; share
                        counts from the hub's ``market/market_caps``, index level from ``^GSPC``)
* ``summary``           (JSON) snapshot date and coverage, latest forward reading
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from tickerlake.analytics import forward_eps as FWD  # noqa: E402
from tickerlake.storage.query import LakeQuery  # noqa: E402

try:
    from core import store  # the hub's storage module (hub folder is on PYTHONPATH)
except ImportError:
    sys.exit("Could not import the hub's core.store: run this through market-compass's run_jobs.py, "
             "or put the market-compass folder on PYTHONPATH.")

MODULE = "revisions"
DATA = PROJECT_ROOT / "data"
ACTION_DAYS = 30
MIN_EPS = 0.10  # a % revision of an estimate near zero is meaningless


def log(msg: str) -> None:
    print(msg, flush=True)


def member_revisions(est: pd.DataFrame) -> pd.DataFrame:
    """Per symbol and snapshot: next-fiscal-year EPS revisions and the revision counts."""
    fy1 = est[est["period"] == "+1y"].set_index(["snapshot_date", "symbol"])
    out = pd.DataFrame(index=fy1.index)
    base = fy1["eps_trend_current"]
    for days in (30, 90):
        prior = fy1[f"eps_trend_{days}d"]
        out[f"rev_{days}d"] = np.where(prior.abs() >= MIN_EPS, (base / prior - 1) * 100, np.nan)
    years = est[est["period"].isin(["0y", "+1y"])].groupby(["snapshot_date", "symbol"])
    out = out.join(years[["up_30d", "down_30d"]].sum(min_count=1), how="outer")
    return out.reset_index()


def sector_view(rev: pd.DataFrame) -> pd.DataFrame:
    g = rev.groupby(["snapshot_date", "gics_sector"])
    up, down = g["up_30d"].sum(), g["down_30d"].sum()
    return pd.DataFrame({
        "names": g["symbol"].nunique(),
        "rev_30d": g["rev_30d"].median(),
        "rev_90d": g["rev_90d"].median(),
        "rising_share": g["rev_30d"].apply(lambda s: (s > 0).mean() * 100 if s.notna().any() else np.nan),
        "breadth": (up - down) / (up + down).replace(0, np.nan) * 100,
    }).reset_index()


def rating_actions(ratings: pd.DataFrame, sectors: pd.Series, end: pd.Timestamp) -> pd.DataFrame:
    recent = ratings[ratings["graded_at"] > end - pd.Timedelta(days=ACTION_DAYS)].copy()
    recent["gics_sector"] = recent["symbol"].map(sectors)
    pt = recent["price_target_action"].fillna("").str.lower()
    held = recent["action"].isin(["main", "reit"])
    flags = pd.DataFrame({
        "gics_sector": recent["gics_sector"],
        "upgrades": recent["action"].eq("up"), "downgrades": recent["action"].eq("down"),
        "targets_raised": held & pt.str.startswith("raise"), "targets_cut": held & pt.str.startswith("lower"),
    }).dropna(subset=["gics_sector"])
    return flags.groupby("gics_sector").sum().astype(int)


def index_forward(q: LakeQuery, est: pd.DataFrame, members: pd.DataFrame) -> pd.DataFrame | None:
    """Forward P/E and EPS of the index per snapshot; None without the hub's market caps."""
    try:
        caps_f = store.load_frame("market", "market_caps")
    except Exception:  # noqa: BLE001 - optional input
        caps_f = None
    if caps_f is None or caps_f.empty:
        log("  forward EPS skipped: no market/market_caps in the hub yet (the market job writes it)")
        return None
    syms = members["symbol"].tolist()
    hub = [s.replace(".", "-") for s in syms]  # the hub uses Yahoo's BRK-B for the lake's BRK.B
    fetched = pd.to_datetime(caps_f["fetched"], utc=True).dt.tz_convert("America/New_York")
    start = min(est["snapshot_date"].min(), fetched.min().tz_localize(None)) - pd.Timedelta(days=10)
    px = q.sql("SELECT symbol, date, close, stock_splits FROM ohlcv "
               "WHERE date >= ? AND list_contains(?, symbol)", [start.date(), syms + ["^GSPC"]])
    px["date"] = pd.to_datetime(px["date"])
    closes = px.pivot_table(index="date", columns="symbol", values="close", aggfunc="last").sort_index()
    splits = (px.loc[px["stock_splits"].fillna(0).gt(0), ["symbol", "date", "stock_splits"]]
              .rename(columns={"stock_splits": "ratio"}))
    # share count = cap / close of the session the cap was fetched after
    cap = pd.Series(caps_f["market_cap"].reindex(hub).to_numpy(), index=syms)
    day = pd.Series(fetched.dt.tz_localize(None).dt.normalize().reindex(hub).to_numpy(), index=syms)
    price = {}
    for s in syms:
        if s in closes and pd.notna(day[s]):
            seen = closes[s].loc[:day[s]].dropna()
            if len(seen):
                price[s] = seen.iloc[-1]
    shares = FWD.company_shares(cap, pd.Series(price, dtype=float), members.set_index("symbol")["cik"])
    ntm = FWD.member_ntm(est, splits)
    level = closes["^GSPC"].dropna() if "^GSPC" in closes else None
    if level is None:
        log("  forward EPS in index points skipped: no ^GSPC in ohlcv yet (the volatility stage adds it)")
    return FWD.index_forward(ntm, closes.drop(columns="^GSPC", errors="ignore"), shares, level)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--demo", action="store_true", help="accepted for the hub; this script never fetches")
    parser.parse_args()

    est_path = DATA / "analyst_estimates" / "analyst_estimates.parquet"
    rat_path = DATA / "analyst_ratings" / "analyst_ratings.parquet"
    if not est_path.exists():
        sys.exit("No analyst estimates in the lake yet: run `tickerlake run --stages analyst` first.")
    with LakeQuery(DATA) as q:
        members = q.sql("SELECT symbol, gics_sector, company_name, cik FROM membership_pit "
                        "WHERE index_name = 'SP500' AND is_current")
        est = q.sql("SELECT * FROM read_parquet(?)", [str(est_path)])
        ratings = q.sql("SELECT * FROM read_parquet(?)", [str(rat_path)]) if rat_path.exists() else None
        est["snapshot_date"] = pd.to_datetime(est["snapshot_date"])
        fwd = index_forward(q, est[est["symbol"].isin(members["symbol"])], members)
    sectors = members.set_index("symbol")["gics_sector"]

    rev = member_revisions(est[est["symbol"].isin(sectors.index)])
    rev["gics_sector"] = rev["symbol"].map(sectors)
    rev = rev.dropna(subset=["gics_sector"])
    history = sector_view(rev)
    latest_date = rev["snapshot_date"].max()
    latest = history[history["snapshot_date"] == latest_date].drop(columns="snapshot_date").set_index("gics_sector")
    if ratings is not None and not ratings.empty:
        latest = latest.join(rating_actions(ratings, sectors, pd.Timestamp(latest_date, tz="UTC")
                                            + pd.Timedelta(days=1)), how="left").fillna(
            {"upgrades": 0, "downgrades": 0, "targets_raised": 0, "targets_cut": 0})
    names = rev[rev["snapshot_date"] == latest_date].drop(columns="snapshot_date")
    names["name"] = names["symbol"].map(members.set_index("symbol")["company_name"])

    store.save_frame(MODULE, "sector_revisions", latest.reset_index())
    store.save_frame(MODULE, "revisions_history", history)
    store.save_frame(MODULE, "revisions_names", names.reset_index(drop=True))
    forward = None
    if fwd is not None and not fwd.empty:
        store.save_frame(MODULE, "forward", fwd)
        forward = {k: (None if pd.isna(v) else v.strftime("%Y-%m-%d") if hasattr(v, "strftime") else float(v))
                   for k, v in fwd.iloc[-1].items()}
    store.save_json(MODULE, "summary", {
        "snapshot_date": latest_date.strftime("%Y-%m-%d"),
        "snapshots": int(rev["snapshot_date"].nunique()),
        "first_snapshot": rev["snapshot_date"].min().strftime("%Y-%m-%d"),
        "members": int(len(sectors)), "covered": int(names["symbol"].nunique()),
        "action_days": ACTION_DAYS,
        "forward": forward,
    })
    log(f"Published revisions for {names['symbol'].nunique()} of {len(sectors)} members "
        f"({latest_date:%Y-%m-%d}, {rev['snapshot_date'].nunique()} snapshot(s)).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
