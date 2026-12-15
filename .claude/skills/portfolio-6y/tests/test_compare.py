"""The like-for-like table's arithmetic: `uv run pytest .claude/skills/portfolio-6y/tests -q`."""

import sys
from pathlib import Path

import numpy as np
import pytest

SKILL = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SKILL / "scripts"))
import compare  # noqa: E402


def test_sell_all_cash_only_pays_the_buy_fee():
    assert compare.sell_all_investable([], 100.0, 1.0, 26.0) == pytest.approx(0.99)


def test_sell_all_taxes_the_gain_and_credits_a_loss():
    gain = compare.sell_all_investable([{"weight": 100.0, "gain": 100.0}], 0.0, 0.0, 26.0)
    loss = compare.sell_all_investable([{"weight": 100.0, "gain": -50.0}], 0.0, 0.0, 26.0)
    assert gain == pytest.approx(1 - 0.26 * 0.5)  # half of today's value is gain
    assert loss == pytest.approx(1 + 0.26 * 1.0)  # the loss equals today's value


def test_real_and_total():
    assert compare.real(2.7, 2.7) == pytest.approx(0.0)
    assert compare.total(0.0) == pytest.approx(0.0)
    assert compare.irr_from_wealth(np.array([1.0]))[0] == pytest.approx(0.0)


def test_sell_all_normalizes_by_traded_part_when_fixed():
    # 15% held fixed -> 85% cash is 100% of the traded part, paying only the 1% buy fee
    assert compare.sell_all_investable([], 85.0, 1.0, 26.0, fixed=15.0) == pytest.approx(0.99)
    # 15% fixed + 85% stock at 0% gain, 0% fee -> 100% of traded part investable
    assert compare.sell_all_investable([{"weight": 85.0, "gain": 0.0}], 0.0, 0.0, 26.0, fixed=15.0) == pytest.approx(1.0)


def test_sell_all_does_not_churn_held_index():
    # Held INDEX is excluded from sell_all_investable (carried on its own hold draws in rows())
    inv = compare.sell_all_investable(
        [{"ticker": "INDEX", "weight": 40.0, "gain": 100.0}, {"ticker": "AAA", "weight": 60.0, "gain": 0.0}],
        0.0,
        1.0,
        26.0,
    )
    assert inv == pytest.approx(0.60 * 0.99 * 0.99)


def test_inflation_of_reads_appraisals_and_falls_back():
    assert compare.inflation_of({"holdings": [], "universe": []}) == compare.INFLATION_PCT
    assert compare.inflation_of({"holdings": [{"us_inflation_pct": 3.2}, {"us_inflation_pct": 3.6}], "universe": []}) == pytest.approx(3.4)
