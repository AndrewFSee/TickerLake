"""Forward (next 12 months) EPS and P/E of an index from consensus snapshots."""

from __future__ import annotations

import pandas as pd
import pytest

from tickerlake.analytics import forward_eps as F


def rows(symbol, snap, fy0_end, fy0, fy1, *, fy0_30=None, fy1_30=None, analysts=10, fy1_end=None):
    fy1_end = fy1_end or (pd.Timestamp(fy0_end) + pd.DateOffset(years=1)).date().isoformat()
    base = {"symbol": symbol, "snapshot_date": snap, "eps_trend_90d": None}
    return [
        {**base, "period": "0y", "period_end": fy0_end, "eps_avg": fy0, "analysts": analysts,
         "eps_trend_30d": fy0 if fy0_30 is None else fy0_30},
        {**base, "period": "+1y", "period_end": fy1_end, "eps_avg": fy1, "analysts": 10,
         "eps_trend_30d": fy1 if fy1_30 is None else fy1_30},
    ]


def test_ntm_blends_the_two_years_by_time_left():
    # half of FY0 left -> half of each year
    est = pd.DataFrame(rows("A", "2026-07-01", "2026-12-31", 10.0, 12.0))
    out = F.member_ntm(est).iloc[0]
    assert out["weight_fy0"] == pytest.approx(183 / 365.25)
    assert out["ntm"] == pytest.approx(out["weight_fy0"] * 10 + (1 - out["weight_fy0"]) * 12)


def test_year_ended_but_not_reported_uses_next_year():
    est = pd.DataFrame(rows("A", "2027-01-15", "2026-12-31", 10.0, 12.0, analysts=8))
    out = F.member_ntm(est).iloc[0]
    assert out["weight_fy0"] == 0 and out["ntm"] == 12.0


def test_stale_end_dates_with_no_analysts_move_a_year_on():
    # Yahoo after a report: new years' numbers, last year's end dates, '0y' with no analysts
    stale = pd.DataFrame(rows("A", "2026-12-14", "2026-10-31", 19.75, 30.69, analysts=0))
    fresh = pd.DataFrame(rows("A", "2026-12-14", "2027-10-31", 19.75, 30.69))
    assert F.member_ntm(stale).iloc[0]["ntm"] == pytest.approx(F.member_ntm(fresh).iloc[0]["ntm"])


def test_snapshots_before_a_split_go_on_todays_share_basis():
    est = pd.DataFrame(rows("A", "2026-11-19", "2027-06-30", 227.5, 289.0)
                       + rows("A", "2026-11-20", "2027-06-30", 28.4, 36.1))
    splits = pd.DataFrame({"symbol": ["A"], "date": [pd.Timestamp("2026-11-20")], "ratio": [8.0]})
    out = F.member_ntm(est, splits).set_index("snapshot_date")["ntm"]
    assert out.iloc[0] == pytest.approx(out.iloc[1], rel=0.01)


def test_index_forward_pe_eps_and_revision():
    est = pd.DataFrame(rows("A", "2026-07-01", "2026-07-01", 0.0, 10.0, fy1_30=8.0)
                       + rows("B", "2026-07-01", "2026-07-01", 0.0, 5.0))
    ntm = F.member_ntm(est)
    closes = pd.DataFrame({"A": [200.0], "B": [50.0]}, index=pd.to_datetime(["2026-07-01"]))
    shares = pd.Series({"A": 1.0, "B": 2.0})
    out = F.index_forward(ntm, closes, shares, pd.Series([4000.0], index=pd.to_datetime(["2026-07-01"]))).iloc[0]
    # caps 200 + 100, earnings 10 + 10
    assert out["forward_pe"] == pytest.approx(15.0)
    assert out["forward_eps"] == pytest.approx(4000 / 15)
    assert out["rev_30d"] == pytest.approx((20 / 18 - 1) * 100)
    assert out["cap_coverage"] == pytest.approx(100.0)


def test_dual_class_counts_once():
    caps = pd.Series({"GOOGL": 3.0e12, "GOOG": 2.9e12, "X": 1.0e11})
    prices = pd.Series({"GOOGL": 300.0, "GOOG": 290.0, "X": 50.0})
    company = pd.Series({"GOOGL": "1652044", "GOOG": "1652044", "X": "1"})
    sh = F.company_shares(caps, prices, company)
    assert sorted(sh.index) == ["GOOGL", "X"]
    assert sh["GOOGL"] == pytest.approx(1.0e10)
