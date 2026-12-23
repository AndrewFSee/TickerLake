"""Bottom-up forward (next 12 months) EPS and forward P/E for an index, from daily consensus snapshots.

Each member's next-12-month EPS blends its current and next fiscal year's consensus by the part of the
current fiscal year still to come: ``w = days to the current fiscal year's end / 365.25`` (clipped to
[0, 1]), ``NTM = w * FY0 + (1 - w) * FY1``. Once FY0 has ended but the snapshot still lists it (the year
is not reported yet), NTM is FY1. Members are added up as earnings (EPS x shares), so:

* forward P/E = sum of market caps / sum of NTM earnings (an aggregate, not a median, and on total
  shares rather than the index's float-adjusted ones)
* forward EPS in index points = index level / forward P/E
* the 30 / 90-day revision repeats the sum with the consensus as it stood 30 / 90 days earlier (same
  fiscal years and weights), so it measures changed estimates, not the calendar rolling forward.

Share counts are held fixed (one count per company, from a recent market cap / price); dual-class
listings count once per company. Each snapshot's EPS is put on today's share basis (divided by the
splits since), since Yahoo's per-share estimates follow the share count of their day (SNDK's 8-for-1
on 2026-11-20 cut its estimates 8x overnight) while stored closes are split-adjusted.

Yahoo's fiscal period end dates can lag the estimates by a year after a company reports: AVGO, SNPS
and TDG in Dec 2026 showed the new year's numbers under last year's end dates, with the '0y' row
listing no analysts. A '0y' row whose end has passed and that has no analysts is read that way (both
ends moved a year on). One whose end has passed but still has analysts is a year not yet reported,
and NTM is then FY1.

Pure functions on plain frames: no I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

YEAR_DAYS = 365.25
REVISION_DAYS = (30, 90)


def split_factor(snapshots: pd.DataFrame, splits: pd.DataFrame | None) -> pd.Series:
    """Product of the splits after each (snapshot_date, symbol): dividing by it gives today's basis.

    splits: symbol, date, ratio (e.g. 8.0 for an 8-for-1, effective on that date's session, which a
    snapshot taken that evening already reflects).
    """
    f = pd.Series(1.0, index=snapshots.index)
    if splits is None or splits.empty:
        return f
    sp = splits[splits["ratio"].gt(0) & splits["ratio"].ne(1)]
    for r in sp.itertuples():
        hit = snapshots["symbol"].eq(r.symbol) & (snapshots["snapshot_date"] < pd.Timestamp(r.date))
        f[hit] *= float(r.ratio)
    return f


def member_ntm(est: pd.DataFrame, splits: pd.DataFrame | None = None) -> pd.DataFrame:
    """Next-12-month EPS per (snapshot_date, symbol), now and as it stood 30 / 90 days earlier.

    ``est`` has symbol, snapshot_date, period ('0y' / '+1y'), period_end, analysts, eps_avg and
    eps_trend_30d / eps_trend_90d (what the same fiscal year's consensus was then). ``splits``
    (symbol, date, ratio) puts every snapshot on today's share basis.
    """
    cols = ["eps_avg"] + [f"eps_trend_{d}d" for d in REVISION_DAYS]
    e = est[est["period"].isin(["0y", "+1y"])].copy()
    e["snapshot_date"] = pd.to_datetime(e["snapshot_date"])
    e["period_end"] = pd.to_datetime(e["period_end"])
    e[cols] = e[cols].div(split_factor(e, splits), axis=0)
    # stale end dates (see the module notes): move both of that snapshot's ends a year on
    analysts = pd.to_numeric(e["analysts"], errors="coerce") if "analysts" in e else pd.Series(np.nan, index=e.index)
    stale = e["period"].eq("0y") & (e["period_end"] < e["snapshot_date"]) & analysts.eq(0)
    shift = stale.groupby([e["snapshot_date"], e["symbol"]]).transform("any")
    e.loc[shift, "period_end"] = e.loc[shift, "period_end"] + pd.DateOffset(years=1)
    wide = e.pivot_table(index=["snapshot_date", "symbol"], columns="period",
                         values=cols + ["period_end"], aggfunc="first")
    if wide.empty:
        return pd.DataFrame(columns=["snapshot_date", "symbol", "weight_fy0", "ntm",
                                     *[f"ntm_{d}d" for d in REVISION_DAYS]])
    snap = wide.index.get_level_values("snapshot_date")
    end0 = pd.to_datetime(wide[("period_end", "0y")]) if ("period_end", "0y") in wide else pd.Series(pd.NaT, index=wide.index)
    w = ((end0 - snap).dt.days / YEAR_DAYS).clip(0, 1).fillna(0.0)
    out = pd.DataFrame({"weight_fy0": w.to_numpy()}, index=wide.index)
    for c, name in zip(cols, ["ntm"] + [f"ntm_{d}d" for d in REVISION_DAYS]):
        fy0 = wide[(c, "0y")] if (c, "0y") in wide else pd.Series(np.nan, index=wide.index)
        fy1 = wide[(c, "+1y")] if (c, "+1y") in wide else pd.Series(np.nan, index=wide.index)
        blended = w * fy0 + (1 - w) * fy1
        # FY0 already over (w = 0) needs FY1 only; otherwise both years must be there
        out[name] = np.where(w.to_numpy() == 0, fy1.to_numpy(), blended.to_numpy())
    return out.reset_index()


def index_forward(ntm: pd.DataFrame, closes: pd.DataFrame, shares: pd.Series,
                  index_level: pd.Series | None = None) -> pd.DataFrame:
    """Aggregate forward P/E, forward EPS and revisions per snapshot date.

    ntm: ``member_ntm`` output. closes: dates x symbols (unadjusted closes). shares: symbol -> share
    count (one listing per company: callers drop the second class). index_level: date -> index close,
    for forward EPS in index points (optional).
    Coverage = share of the members' total market cap (on that date) that has an NTM estimate.
    """
    rows = []
    closes = closes.sort_index()
    shares = shares.dropna()
    shares = shares[shares > 0]
    for date, g in ntm.groupby("snapshot_date"):
        px = closes.loc[:date].iloc[-1] if len(closes.loc[:date]) else pd.Series(dtype=float)
        g = g.set_index("symbol")
        syms = shares.index.intersection(px.dropna().index)
        cap_all = (shares[syms] * px[syms]).sum()
        have = syms.intersection(g.index[g["ntm"].notna()])
        if not len(have) or cap_all <= 0:
            continue
        cap = shares[have] * px[have]
        earn = (shares[have] * g.loc[have, "ntm"]).sum()
        row = {"snapshot_date": date, "names": len(have), "cap_coverage": cap.sum() / cap_all * 100,
               "forward_pe": cap.sum() / earn if earn > 0 else np.nan,
               "ntm_earnings": earn}
        for d in REVISION_DAYS:
            both = have.intersection(g.index[g[f"ntm_{d}d"].notna()])
            then = (shares[both] * g.loc[both, f"ntm_{d}d"]).sum()
            now = (shares[both] * g.loc[both, "ntm"]).sum()
            row[f"rev_{d}d"] = (now / then - 1) * 100 if then > 0 else np.nan
        if index_level is not None and len(index_level.loc[:date]):
            level = float(index_level.sort_index().loc[:date].iloc[-1])
            row["index_level"] = level
            row["forward_eps"] = level / row["forward_pe"] if row["forward_pe"] > 0 else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def company_shares(caps: pd.Series, prices: pd.Series, company: pd.Series) -> pd.Series:
    """Share count per symbol = market cap / price, keeping one listing per company.

    Yahoo reports each class of a dual-class company with the whole company's cap, so the class with
    the larger cap is kept (the other would count the company twice).
    """
    sh = (caps / prices).replace([np.inf, -np.inf], np.nan).dropna()
    sh = sh[sh > 0]
    keep = (pd.DataFrame({"cap": caps.reindex(sh.index), "co": company.reindex(sh.index)})
            .assign(co=lambda d: d["co"].fillna(pd.Series(d.index, index=d.index)))
            .sort_values("cap", ascending=False)
            .drop_duplicates("co").index)
    return sh[keep]
