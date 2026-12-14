"""Dec 14, 2026: country risk in the bar, the candidates' concentration line, and retained cash at the reveal. No
network, no real data."""

import sys
from pathlib import Path

import pandas as pd
import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import dossier  # noqa: E402
import history  # noqa: E402
import reveal  # noqa: E402
from fq.universe import sovereign_spread  # noqa: E402


def test_bar_takes_the_riskier_of_headquarters_and_reporting_economy():
    hk_rmb, where = reveal.country_spread({"country": "Hong Kong", "financialCurrency": "CNY"})
    assert where == "China"
    assert hk_rmb == pytest.approx(sovereign_spread("China") * reveal.EQUITY_TO_DEBT_VOL)
    hk_hkd, where = reveal.country_spread({"country": "Hong Kong", "financialCurrency": "HKD"})
    assert where == "Hong Kong" and hk_hkd < hk_rmb
    # a currency shared by many countries says nothing: the headquarters decides
    eur, where = reveal.country_spread({"country": "Netherlands", "financialCurrency": "EUR"})
    assert where == "Netherlands" and eur == pytest.approx(sovereign_spread("Netherlands") * 1.5)
    # an unknown country is the US: no spread
    assert reveal.country_spread({"country": None, "financialCurrency": "USD"})[0] == 0.0


def test_every_mapped_currency_country_is_in_the_spread_table():
    from fq.universe import _sovereign_spread_table, industry_key

    table = _sovereign_spread_table()
    assert [c for c in reveal.CURRENCY_COUNTRY.values() if industry_key(c) not in table] == []


def test_concentration_flags_a_country_group_above_the_cap():
    chosen = [{"ticker": t, "verdict": "OUTPERFORM CANDIDATE"} for t in ("A", "B", "C", "D")]
    facts = {"A": {"country": "China"}, "B": {"country": "Hong Kong"}, "C": {"country": "China"},
             "D": {"country": "United Kingdom"}}  # fmt: skip
    line = history._concentration(chosen, facts)
    assert "China / Hong Kong 3" in line and "more than 35%" in line
    spread = {**facts, "A": {"country": "Japan"}, "C": {"country": "Germany"}}
    assert "more than" not in history._concentration(chosen, spread)
    assert history._concentration([{"ticker": "A", "verdict": "WATCH"}], facts) == ""


def _row(model="operating", reps=(10.0, 10.0), oe=(100.0, 100.0)):
    d = {"Business_Model": model}
    for p, r, o in zip(("Y1", "Y0"), reps, oe, strict=True):
        d[f"Repurchase Of Capital Stock_{p}"] = -r
        d[f"Owner_Earnings_{p}"] = o
    return pd.Series(d)


def test_cash_kept_follows_the_surplus_cash_rule():
    assert dossier.cash_kept(_row(), 4.0) == 0.5
    assert dossier.cash_kept(_row(), 3.25) == 0.0
    assert dossier.cash_kept(_row("bank"), 4.5) == 0.0
    assert dossier.cash_kept(_row("holding"), 4.5) == 0.0


def test_buyback_share_over_the_record():
    assert dossier.buyback_share(_row(reps=(10.0, 30.0), oe=(100.0, 100.0))) == pytest.approx(0.2)
    assert dossier.buyback_share(pd.Series({"Business_Model": "operating"})) != dossier.buyback_share(_row())  # NaN


def test_retained_terms_need_a_grade_and_a_record(monkeypatch):
    app = {"ticker": "X", "set": "benchmark"}
    monkeypatch.setattr(reveal.returns, "_record", lambda a: {"ROIC_Ex_Goodwill": 30.0})
    good = pd.Series({"Management": 4.0})
    terms = reveal.retained_terms(app, _row(), good)
    assert terms == {"roic_pct": 20.0, "keep": 0.5, "buyback_record": 0.1}
    assert reveal.retained_terms(app, _row(), None) is None  # ungraded counts as 3: nothing credited
    assert reveal.retained_terms(app, _row("insurer"), good) is None
    monkeypatch.setattr(reveal.returns, "_record", lambda a: {})
    assert reveal.retained_terms(app, _row(), good) is None  # no ROIC on record: the engine as before
