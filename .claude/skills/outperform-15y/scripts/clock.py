"""The report clock (Dec 14, 2026): which reporting period has probably been published by now, from the dates the
pipeline holds and the company's cadence, without asking Yahoo.

Why: the dossier's freshness check flagged a newer report only once Yahoo's balance sheet held it, and Yahoo lags
half-year reporters (Hong Kong, the UK, Singapore) by weeks or months. Want Want's half-year to Sep 30, 2026 was out
(profit -40%, no interim dividend) while the dossier printed "Consistent" on Dec 13. The clock asks a search for the
period whenever its report should exist, whether or not Yahoo has it. Pure functions: no network, no price."""

from __future__ import annotations

import pandas as pd

REPORT_LAG_DAYS = 45  # after a period ends, its report is taken as probably published (HKEX: 2 months for interims)
QUARTERLY, HALF_YEARLY = 3, 6


def _ts(v) -> pd.Timestamp:
    d = pd.to_datetime(v, errors="coerce")
    return d.tz_localize(None) if pd.notna(d) and d.tzinfo else d


def cadence_months(row) -> int:
    """3 when the pipeline holds quarterly periods (`PeriodEnd_Q0`, `PeriodEnd_Q1` three months apart), else 6: a
    company with no quarters on record reports by halves (or Yahoo does not carry its quarters; a half is the safe
    assumption, as a quarterly reporter then trips the clock a quarter late, never early)."""
    q0, q1 = _ts(row.get("PeriodEnd_Q0")), _ts(row.get("PeriodEnd_Q1"))
    if pd.notna(q0) and pd.notna(q1) and 60 <= (q0 - q1).days <= 120:
        return QUARTERLY
    return HALF_YEARLY


def latest_held(row, live_quarter=None) -> pd.Timestamp:
    """The newest period end the appraisal can read: the pipeline's TTM, its latest quarter, Yahoo's live quarter."""
    dates = [
        _ts(row.get("PeriodEnd_TTM")),
        _ts(row.get("PeriodEnd_Q0")),
        _ts(row.get("PeriodEnd_Y0")),
        _ts(live_quarter),
    ]
    dates = [d for d in dates if pd.notna(d)]
    return max(dates) if dates else pd.NaT


def _add_months(d: pd.Timestamp, months: int) -> pd.Timestamp:
    return (d + pd.DateOffset(months=months)) + pd.offsets.MonthEnd(0)


def probably_out(latest, months: int, today=None, lag_days: int = REPORT_LAG_DAYS) -> pd.Timestamp:
    """The newest period end after `latest` whose report has probably been published by `today` (its end plus
    `lag_days` has passed); NaT when none."""
    latest = _ts(latest)
    if pd.isna(latest):
        return pd.NaT
    today = _ts(today) if today is not None else pd.Timestamp.today().normalize()
    found, end = pd.NaT, _add_months(latest, months)
    while end + pd.Timedelta(days=lag_days) <= today:
        found, end = end, _add_months(end, months)
    return found
