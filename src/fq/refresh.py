"""Which cached companies need fresh fundamentals; the rest only get new prices.

Pure functions: `now` is passed in, nothing is fetched. A due date (earnings call, expected quarterly
or annual filing) only triggers when it falls after the last fetch, so a company that reports
half-yearly or late costs at most one extra fetch per cycle. `select` spends a run's budget of full
fetches by priority; the rest wait for a later run (they still get new prices).

The probe (Dec 5, 2026, user's request: find new reports without full fetches, the listed companies first): for the
companies `pipeline.probe_targets` names, the due-date guesses (`GUESSES`) give way to one light `info` request
(`fetch.probe`) whose `lastFiscalYearEnd` / `mostRecentQuarter` say whether Yahoo has a newer period than the cache
(`probe_reason`); a full fetch follows only then. The guesses missed what they could not see: AAPL, fetched Nov 5,
2026 a week after its Oct 30 report, before Yahoo's statements had it, would have waited until late December.
"""

import pandas as pd

from fq import settings as S

# In priority order (`select`): no data, then new reports, then what only improves data already there.
REASONS = (
    "new",
    "split",
    "new report",
    "earnings passed",
    "annual due",
    "quarter due",
    "new fields",
    "incomplete",
    "old",
)


def _stamp(value) -> pd.Timestamp | None:
    if value is None or (not isinstance(value, str) and pd.isna(value)):
        return None
    if isinstance(value, int | float):  # Yahoo epoch seconds (earningsTimestamp)
        return pd.Timestamp(value, unit="s")
    stamp = pd.to_datetime(value, errors="coerce")
    return None if pd.isna(stamp) else stamp


# The reasons that guess a report from dates; a probed company is asked instead (`probe_reason`).
GUESSES = ("earnings passed", "annual due", "quarter due")
PROBE_EVERY_DAYS = 2  # a probed company is asked again after this (one light request)
# Yahoo's `info` named a newer period at the last full fetch but its statements did not have it yet (they lag by days):
# the fetch is tried again after this, not every run.
PROBE_RETRY_DAYS = 7
# `info` dates and statement labels of one period differ by days (AAPL: year to Sep 26, statements say Sep 30).
SAME_PERIOD_DAYS = 45
PROBE_COLUMNS = ("Probe_FY_End", "Probe_Quarter_End")  # what `info` said at the last full fetch (`fetch.fetch_ticker`)


# Missing in both TTM and the latest annual report = a failed download worth retrying. Not every
# critical concept: banks and insurers never report Operating Income, so they would retry for ever.
# Operating Cash Flow catches an empty cash-flow statement (CVX once came back without one).
RETRY_CONCEPTS = ("Total Revenue", "Net Income", "Operating Cash Flow")


def _incomplete(row: pd.Series, cfg: S.Settings) -> bool:
    """No TTM, or revenue / net income / operating cash flow missing in both TTM and the latest annual report."""
    if _stamp(row.get("PeriodEnd_TTM")) is None:
        return True
    return any(all(pd.isna(row.get(f"{concept}_{p}")) for p in ("TTM", cfg.latest)) for concept in RETRY_CONCEPTS)


def reason(row: pd.Series, cfg: S.Settings, now: pd.Timestamp, guesses: bool = True) -> str | None:
    """Why this cached company needs a full fetch, or None when a price refresh is enough. Without `guesses` the
    reasons in `GUESSES` are skipped (a probed company: `probe_reason` decides those)."""
    fetched = _stamp(row.get("Fetched_At"))
    if fetched is None:
        return "old"

    def due(when: pd.Timestamp | None) -> bool:
        return when is not None and fetched < when <= now

    if isinstance(row.get("Split_Pending"), str):  # its share counts predate a split (`fetch.new_split`)
        return "split"
    if not guesses:
        return _other_reason(row, cfg, now, fetched)
    earnings = _stamp(row.get("earningsTimestamp"))
    if earnings is not None and fetched < earnings <= now - pd.Timedelta(days=cfg.earnings_settle_days):
        return "earnings passed"
    quarter = _stamp(row.get("last_quarter")) or _stamp(row.get("PeriodEnd_TTM"))
    if quarter is not None and due(quarter + pd.DateOffset(months=3) + pd.Timedelta(days=cfg.report_lag_days)):
        return "quarter due"
    annual = _stamp(row.get(f"PeriodEnd_{cfg.latest}"))
    if annual is not None and due(annual + pd.DateOffset(years=1) + pd.Timedelta(days=cfg.annual_report_lag_days)):
        return "annual due"
    return _other_reason(row, cfg, now, fetched)


def _other_reason(row: pd.Series, cfg: S.Settings, now: pd.Timestamp, fetched: pd.Timestamp) -> str | None:
    """The reasons that do not guess a report: new fields, an old fetch, incomplete data."""
    if row.get("Fields_Version") != S.FIELDS_VERSION:  # fetched before a row was added to what we collect
        return "new fields"
    if (now - fetched).days > cfg.max_cache_age_days:
        return "old"
    if (now - fetched).days > cfg.incomplete_retry_days and _incomplete(row, cfg):
        return "incomplete"
    return None


def plan(existing: pd.DataFrame | None, tickers: list[str], cfg: S.Settings, now: pd.Timestamp,
         probed: frozenset[str] | set[str] = frozenset()) -> dict[str, str]:  # fmt: skip
    """Tickers needing a full fetch, with the reason; the others only need a price refresh. Tickers in `probed` are
    planned without the date guesses (`GUESSES`): the probe asks Yahoo instead."""
    rows = {} if existing is None or existing.empty else {r["Ticker"]: r for _, r in existing.iterrows()}
    out = {}
    for ticker in tickers:
        why = "new" if ticker not in rows else reason(rows[ticker], cfg, now, guesses=ticker not in probed)
        if why:
            out[ticker] = why
    return out


def probe_due(row: pd.Series, now: pd.Timestamp) -> bool:
    """True when the company was neither fully fetched nor probed in the last `PROBE_EVERY_DAYS`."""
    last = [s for s in (_stamp(row.get("Fetched_At")), _stamp(row.get("Probed_At"))) if s is not None]
    return not last or (now - max(last)).days >= PROBE_EVERY_DAYS


def _day(value) -> pd.Timestamp | None:
    """A date from Yahoo epoch seconds or an ISO string, at midnight (`info` dates and stored ones compare equal)."""
    stamp = _stamp(value)
    return None if stamp is None else stamp.normalize()


def _newer(claimed: pd.Timestamp | None, held: pd.Timestamp | None) -> bool:
    return claimed is not None and held is not None and claimed > held + pd.Timedelta(days=SAME_PERIOD_DAYS)


def probe_reason(row: pd.Series, probe: dict, cfg: S.Settings, now: pd.Timestamp) -> str | None:
    """Returns "new report" when Yahoo's `info` (`probe`: `lastFiscalYearEnd`, `mostRecentQuarter`) names a fiscal year or
    quarter newer than the cached latest annual period / newest quarter, else None.

    A period `info` already named at the last full fetch (`PROBE_COLUMNS`) was not yet in Yahoo's statements then:
    fetched again only once that fetch is `PROBE_RETRY_DAYS` old. A company without a quarterly record is judged on
    its fiscal year alone."""
    fy, quarter = (_day(probe.get(k)) for k in ("lastFiscalYearEnd", "mostRecentQuarter"))
    held_fy = _stamp(row.get(f"PeriodEnd_{cfg.latest}"))
    held_q = _stamp(row.get("last_quarter")) or _stamp(row.get("PeriodEnd_TTM"))
    if not (_newer(fy, held_fy) or _newer(quarter, held_q)):
        return None
    fetched = _stamp(row.get("Fetched_At"))
    said = tuple(_day(row.get(c)) for c in PROBE_COLUMNS)
    if fetched is not None and said == (fy, quarter) and (now - fetched).days < PROBE_RETRY_DAYS:
        return None
    return "new report"


def select(run_due: dict[str, str], bench_due: dict[str, str], cap: int) -> tuple[list[str], list[str]]:
    """(tickers to fetch now, tickers deferred to a later run) from the due companies of the run and of
    its benchmark (`plan`). The run's own new tickers are always fetched: without data they cannot be
    ranked. Within `cap` more (0 = no cap): the run's due companies, then the benchmark's, each by
    `REASONS` order."""
    priority = {r: i for i, r in enumerate(REASONS)}

    def ordered(due: dict[str, str]) -> list[str]:
        return sorted(due, key=lambda t: priority[due[t]])

    must = [t for t in run_due if run_due[t] == "new"]
    rest = [t for t in ordered(run_due) if t not in must] + [t for t in ordered(bench_due) if t not in run_due]
    room = len(rest) if cap <= 0 else max(cap - len(must), 0)
    return must + rest[:room], rest[room:]
