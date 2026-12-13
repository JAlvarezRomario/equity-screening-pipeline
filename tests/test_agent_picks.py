"""Agent's 15-year picks: the outperform-15y appraisals as a list (no network, no model)."""

import json

import pandas as pd

from fq import grading
from fq.report import agent_picks as ap
from fq.report import highlights as hl


def _stored(tmp_path, rows):
    path = tmp_path / "history.json"
    path.write_text(json.dumps(rows), encoding="utf-8")
    return ap.load(path)


def _row(ticker, verdict="WATCH", price=10.0, max_buy=8.0, odds=30.0):
    return {"ticker": ticker, "verdict": verdict, "price_usd": price, "max_buy_price_usd": max_buy,
            "base_irr": 11.0, "p_edge_shrunk_pct": odds, "analysed_at": "2026-12-12"}  # fmt: skip


def test_the_qualifying_come_first_then_the_closest_and_rejects_never(tmp_path):
    stored = _stored(tmp_path, [
        _row("FAR", max_buy=5.0), _row("NEAR", max_buy=9.5), _row("LOW", "OUTPERFORM CANDIDATE", max_buy=11.0, odds=40),
        _row("HIGH", "OUTPERFORM CANDIDATE", max_buy=12.0, odds=50), _row("NO", "REJECT", max_buy=20.0),
        _row("RAN", "OUTPERFORM CANDIDATE", max_buy=9.0),
    ])  # fmt: skip
    df = pd.DataFrame({"Ticker": ["FAR", "NEAR", "LOW", "HIGH", "NO", "RAN", "OTHER"], "currentPrice": 10.0,
                       "currency": "USD"})  # fmt: skip
    out = ap.picks(ap.attach(df, stored), 50)
    assert out["Ticker"].tolist() == ["HIGH", "LOW", "NEAR", "RAN", "FAR"]
    assert out["Agent_Pass"].tolist() == [True, True, False, False, False]
    assert hl.fails(out).tolist() == [False, False, True, True, True]


def test_the_price_is_todays_and_a_split_is_not_compared(tmp_path):
    stored = _stored(tmp_path, [_row("MOVED", "OUTPERFORM CANDIDATE", price=1.3, max_buy=1.4),
                                _row("SPLIT", "OUTPERFORM CANDIDATE", price=100.0, max_buy=110.0)])  # fmt: skip
    # A pence quote: `currentPrice` is stored in US dollars whatever the quote currency, so nothing is converted.
    df = pd.DataFrame({"Ticker": ["MOVED", "SPLIT"], "currentPrice": [1.2, 10.0], "currency": ["GBp", "USD"]})
    out = ap.attach(df, stored)
    assert round(out["Agent_Price_to_Max"].iloc[0], 3) == round(1.2 / 1.4, 3)
    assert pd.isna(out["Agent_Price_to_Max"].iloc[1])
    assert ap.picks(out, 20)["Agent_Pass"].tolist() == [True, False]


def test_without_appraisals_the_list_is_empty_and_never_checked_again(tmp_path):
    df = pd.DataFrame({"Ticker": ["A"], "currentPrice": [1.0]})
    assert ap.load(tmp_path / "none.json").empty
    assert ap.picks(ap.attach(df, ap.load(tmp_path / "none.json")), 20).empty
    assert grading.check_kind(ap.AGENT_LIST) is None
    assert hl.TAB[ap.AGENT_LIST].group == "list" and ap.AGENT_LIST not in hl.THE_LIST_SOURCES
