"""The inflation-shock gross margin the cache remembers (Dec 4, 2026): `fetch.remember_shock_margin` keeps the report
of the highest US inflation as Yahoo's window moves on, `quality._gross_margin_held` reads it, `health` warns when
the figure goes blank. Synthetic data, no network."""

import numpy as np
import pandas as pd

from conftest import make_raw
from fq import fetch, health
from fq.metrics import calculate_metrics

US = {"USA": {2021: 4.7, 2022: 8.0, 2023: 4.1, 2024: 2.9, 2025: 2.7, 2026: 2.6}}


def _row(cfg, ends: list[str], margins: list[float], **extra) -> dict:
    row = {"Ticker": "A", **extra}
    for p, end, m in zip(cfg.annual_years, ends, margins, strict=False):
        row |= {f"PeriodEnd_{p}": pd.Timestamp(end), f"Total Revenue_{p}": 1000.0, f"Gross Profit_{p}": m * 10}
    return row


def test_the_shock_year_is_kept_when_it_leaves_the_window(cfg):
    old = pd.DataFrame([_row(cfg, ["2025-12-31", "2024-12-31", "2023-12-31", "2022-12-31"], [40, 41, 39, 30])])
    first = fetch.remember_shock_margin(old, None, US, cfg)
    assert first.loc[0, "Shock_Gross_Margin"] == 30 and first.loc[0, "Shock_Inflation_US"] == 0.08
    # The FY2026 report arrives: 2022 is gone from Yahoo's window, the cached row still had it.
    new = pd.DataFrame([_row(cfg, ["2026-12-31", "2025-12-31", "2024-12-31", "2023-12-31"], [42, 40, 41, 39])])
    kept = fetch.remember_shock_margin(new, first, US, cfg)
    assert kept.loc[0, "Shock_Gross_Margin"] == 30 and kept.loc[0, "Shock_PeriodEnd"] == pd.Timestamp("2022-12-31")
    # And again a year later, from the remembered columns alone.
    later = pd.DataFrame([_row(cfg, ["2027-12-31", "2026-12-31", "2025-12-31", "2024-12-31"], [43, 42, 40, 41])])
    assert fetch.remember_shock_margin(later, kept, US, cfg).loc[0, "Shock_Gross_Margin"] == 30


def test_no_gross_profit_remembers_nothing(cfg):
    row = _row(cfg, ["2025-12-31", "2024-12-31", "2023-12-31"], [40, 41, 39])
    row = {k: (np.nan if k.startswith("Gross Profit") else v) for k, v in row.items()}
    out = fetch.remember_shock_margin(pd.DataFrame([row]), None, US, cfg)
    assert out[list(fetch.SHOCK_COLUMNS)].isna().all(axis=None)


def test_the_remembered_shock_counts_only_when_hotter_than_the_window(cfg):
    raw = make_raw(cfg, n=3)
    for p in cfg.fiscal_years:
        raw[f"Gross Profit_{p}"] = 0.4 * raw[f"Total Revenue_{p}"]  # a steady 40% margin
    raw.loc[1, ["Shock_Gross_Margin", "Shock_Inflation_US"]] = [10.0, 0.5]  # far hotter than any year in the window
    raw.loc[2, ["Shock_Gross_Margin", "Shock_Inflation_US"]] = [10.0, 0.0]  # cooler: the window's own peak decides
    df = calculate_metrics(raw, cfg)
    peak = df.loc[0, [f"Inflation_US_{p}" for p in cfg.fiscal_years]].max()
    if peak < 0.04:  # no shock in the synthetic window: blank unless one is remembered
        assert pd.isna(df.loc[0, "Gross_Margin_Held"]) and pd.isna(df.loc[2, "Gross_Margin_Held"])
    else:
        assert np.isclose(df.loc[0, "Gross_Margin_Held"], 0.0) and np.isclose(df.loc[2, "Gross_Margin_Held"], 0.0)
    assert np.isclose(df.loc[1, "Gross_Margin_Held"], 30.0)  # 40% today against the remembered 10%


def test_a_warning_when_the_pricing_power_test_goes_blank(caplog):
    known = pd.DataFrame({"Gross_Margin_StdDev": [1.0] * 10, "Gross_Margin_Held": [0.5] * 9 + [np.nan]})
    assert health.pricing_power_coverage(known) == 0.9
    blank = known.assign(Gross_Margin_Held=[0.5] * 5 + [np.nan] * 5)
    with caplog.at_level("WARNING"):
        health.warn_pricing_power(known)
        assert not caplog.records
        health.warn_pricing_power(blank)
    assert "50%" in caplog.text
