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
