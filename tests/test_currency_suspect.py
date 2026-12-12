"""Statements in dollars under another currency's tag: the signal, the confirmed list, the archive relabel."""

import pandas as pd

from fq import fx, health, statements
from fq.universe import financial_currency_overrides


def test_dollars_tagged_pounds_or_hong_kong_dollars_are_flagged():
    # Net income of 100 (really dollars) read as GBP at 1.30: 130 "USD" against 100 that the market prices.
    assert fx.statement_currency_suspect(130.0, 1500.0, 15.0, 1.30)
    assert fx.statement_currency_suspect(12.8, 1500.0, 15.0, 0.128)


def test_true_local_reporter_and_close_currencies_are_not():
    assert not fx.statement_currency_suspect(100.0, 1500.0, 15.0, 1.30)  # pounds, priced as pounds
    assert not fx.statement_currency_suspect(108.9, 1500.0, 15.0, 1.089)  # the euro cannot be told apart
    assert not fx.statement_currency_suspect(-130.0, 1500.0, 15.0, 1.30)  # a loss says nothing
    assert not fx.statement_currency_suspect(130.0, 1500.0, None, 1.30)


def test_confirmed_list_is_read_and_silences_health():
    overrides = financial_currency_overrides()
    assert overrides["FOUR.L"] == "USD"
    df = pd.DataFrame({
        "Ticker": ["FOUR.L", "NEW.L", "OK.L"],
        "Net Income_TTM": [130.0, 130.0, 100.0],
        "marketCap": [1500.0] * 3,
        "trailingPE": [15.0] * 3,
        "Fin_Rate": [1.30] * 3,
    })  # fmt: skip
    assert health.currency_suspects(df) == ["NEW.L"]


def test_relabel_keeps_every_row_and_moves_only_the_wrong_tag():
    archive = pd.DataFrame({c: [None, None] for c in statements.COLUMNS}).assign(Currency=["GBP", "EUR"], Value=[1, 2])
    out = statements.relabel(archive, "GBP", "USD")
    assert len(out) == 2
    assert out["Currency"].tolist() == ["USD", "EUR"]
    assert out["Value"].tolist() == [1, 2]
    pence = archive.assign(Currency=["GBp", "GBP"])
    assert statements.relabel(pence, {"GBp", "GBP"}, "USD")["Currency"].tolist() == ["USD", "USD"]
