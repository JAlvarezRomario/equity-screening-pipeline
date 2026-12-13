"""The site's one yield hurdle, the record facts the outperform-15y dossier reads (`fq.intrinsic`), and the grading
helpers that outlived the AI value passes (removed Dec 13, 2026): price talk stripped from stored research, the budget,
the check gate."""

import pandas as pd
import pytest

from fq import forward, grading, intrinsic, pipeline


def test_the_rate_starts_from_the_one_hurdle():
    # Dec 4, 2026: the Treasury, at least 6%, plus the country's sovereign spread.
    assert intrinsic.hurdle(4.86, 0.0) == 6.0 and intrinsic.hurdle(7.0, 1.5) == 8.5
    assert intrinsic.hurdle(float("nan"), None) == 6.0 and intrinsic.hurdle(5.0, -0.3) == 6.0
    rows = intrinsic.hurdle(pd.Series([4.0, 6.5]), pd.Series([2.0, float("nan")]))
    assert rows.tolist() == [8.0, 6.5]


def test_the_earnings_cap_counts_the_latest_year_once():
    row = pd.Series({"Owner_Earnings_Y1": 100e6, "Owner_Earnings_Y0": 100e6, "Owner_Earnings_TTM": 400e6,
                     "PeriodEnd_Y0": "2025-12-31", "PeriodEnd_TTM": "2026-03-31"})  # fmt: skip
    assert intrinsic.facts(row)["cap"] == pytest.approx(250.0)  # TTM shares three quarters with Y0: Y0 left out
    later = row.copy()
    later["PeriodEnd_TTM"] = "2026-09-30"  # half a year or more apart: Y0 holds quarters the TTM does not
    assert intrinsic.facts(later)["cap"] == pytest.approx(100.0)  # 100, 100, 400: a spike, held at the median


@pytest.mark.parametrize("record, cyclical, cap", [
    ([60, 70, 80, 90, 100], False, 100.0),  # rose every year: the latest, not ~1.5 years back (was 80, the mean)
    ([60, 70, 80, 90, 100], True, 80.0),  # a cyclical: the lower of median and mean
    ([50, 50, 50, 50, 120], False, 50.0),  # a spike: the median
])  # fmt: skip
def test_the_earnings_cap_is_the_records_normal_level(record, cyclical, cap):
    # Dec 6, 2026 (consultant review): the same normal level Value reads (`normalise._pick_level`), not the mean.
    row = pd.Series({f"Owner_Earnings_{p}": v * 1e6 for p, v in zip(("Y3", "Y2", "Y1", "Y0", "TTM"), record, strict=True)}
                    | {"PeriodEnd_Y0": "2025-12-31", "PeriodEnd_TTM": "2026-12-31", "Cyclical": cyclical})  # fmt: skip
    assert intrinsic.facts(row)["cap"] == pytest.approx(cap)


@pytest.mark.parametrize("leak", [
    "AcadeMedia trades at a 13.0% Owner Yield and 10.9x Forward P/E.",
    "Buying back stock at a forward P/E near 10x is textbook value creation.",
    "Acquisitions / market cap average 0.1%.",
    "Given the $2.2B market cap vs. $1.8B EV, leverage is low.",
    "Distributions support a dividend yield above 6%.",
    "It repurchased shares at low valuation multiples.",
    "Net cash is 35% of its market value.",
    "The stock is cheap.", "It refuses to buy back deeply discounted shares.",
])  # fmt: skip
def test_price_talk_is_taken_out_sentence_by_sentence(leak):
    text = f"Margins held through the cycle. {leak} The family owns a third of the company."
    out = grading.strip_prices(text)
    assert out == "Margins held through the cycle. The family owns a third of the company."


def test_the_research_passes_every_finding_without_prices():
    grade = pd.Series({"Moat": 4.0, "Management": 3.5, "Report_1": "Wide moat.", "Report_2": "It trades at 9x earnings.",
                       "Synthesis": "A fine business."})  # fmt: skip
    check = pd.Series({"Report": "Normal margins near 10%.", "NAV_Base": 120.0})
    out = grading._research(grade, {"book": check})
    assert "Moat 4.00 of 5, management 3.50" in out and "Wide moat." in out and "A fine business." in out
    assert "going concern, $m: 120.0" in out and "Normal margins" in out and "9x" not in out


def test_the_budget_counts_calls_in_flight():
    b = grading.Budget(1.0)
    b.take(0.6)
    with pytest.raises(grading.BudgetSpent):
        b.take(0.6)
    b.settle(0.6, 0.1)
    b.take(0.6)
    assert b.spent == pytest.approx(0.1) and not b.room(0.5)


def test_a_split_since_the_full_fetch_keeps_the_old_price_and_asks_for_a_full_fetch():
    from fq import fetch, refresh
    from fq.settings import Settings

    days = pd.date_range("2026-11-20", periods=8, tz="Asia/Tokyo")
    splits = pd.DataFrame(0.0, index=days, columns=["A", "B", "C"])
    splits.loc[days[7], "A"] = 4.0  # Nov 27
    row = lambda **k: pd.Series({"Ticker": "A", "Fetched_At": "2026-11-14 11:02", "Splits": None} | k)  # noqa: E731
    assert fetch.new_split(row(), splits) == "2026-11-27"
    assert fetch.new_split(row(Fetched_At="2026-11-28 09:00"), splits) is None  # fetched after it
    assert fetch.new_split(row(Splits="2026-11-27 x4", Fetched_At="2026-11-27 23:00"), splits) is None
    assert fetch.new_split(row(Ticker="B"), splits) is None and fetch.new_split(row(), None) is None
    now = pd.Timestamp("2026-11-29")
    assert refresh.reason(row(Split_Pending="2026-11-27"), Settings(), now) == "split"


def test_the_check_gate_gets_what_the_book_verdict_reads(cfg):
    cols = ["Ticker", "Kind", "Pass", "Checked_At", "Topics", "NAV_Base"]
    grading.save_checks(pd.DataFrame([["A", "book", False, pd.Timestamp("2026-11-14"), "[]", 80.0]], columns=cols),
                        cfg.data_dir / "checks.parquet")  # fmt: skip
    gate = pd.read_parquet(forward.freeze_check_gate(pipeline.gate_checks(cfg), cfg.data_dir / "gate.parquet"))
    assert gate["Pass"].tolist() == [True]  # short of the book, but the estimate holds


def test_a_waiting_budget_lets_a_call_start_once_the_calls_in_flight_settle():
    import threading

    b = grading.Budget(1.0, wait=True)
    b.take(0.6)
    started = threading.Event()
    t = threading.Thread(target=lambda: (b.take(0.6), started.set()))
    t.start()
    assert not started.wait(0.2)  # waits: 0.6 in flight
    b.settle(0.6, 0.1)
    t.join(2)
    assert started.is_set() and b.room(0.9) and not b.room(0.95)  # against what is spent: $0.10
    b.settle(0.6, 0.6)
    with pytest.raises(grading.BudgetSpent):  # nothing in flight and still no room: refused, not waited
        b.take(0.6)
