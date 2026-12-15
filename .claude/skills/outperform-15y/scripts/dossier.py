"""Step 1 of outperform-15y: a price-free dossier per ticker, from the pipeline's stored output only (no network).

    uv run python .claude/skills/outperform-15y/scripts/dossier.py TICKER [TICKER ...] [--set benchmark]

Prints each dossier and saves it to output/analyses/.work/<TICKER>_dossier.md. Built from `statements_block` (the
statements, payout, price-free facts, flags and holders; tested to carry no price) and `grading._research` (the moat
and management reports and the earnings and book checks, price talk stripped), plus the forensic gates, the
per-share owner-earnings record and the cross-border frictions, and the outside view (peer percentiles and base rates
from the benchmark's price-free columns). Never the price, market cap, a yield, Value, Rank, beta or momentum. (The
pipeline's two AI value passes, whose words it showed from Dec 10, 2026, were removed on Dec 13, 2026.)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

from fq import fx, grading, intrinsic
from fq.metrics.common import DA_CONCEPTS, _row_years
from fq.report import dividend_record
from fq.settings import Settings
from fq.universe import dividend_wht, financial_currency_overrides

sys.path.insert(0, str(Path(__file__).resolve().parent))
import clock  # noqa: E402  same folder: the report clock
import firewall  # noqa: E402  same folder: tickers shown by screen.py --explain are refused for 24 h
import reveal  # noqa: E402  same folder: country_spread (price-free)

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "output" / "analyses" / ".work"
_CFG = Settings()
PERIODS = tuple(_CFG.chronological)
QUARTERS = ("Q4", "Q3", "Q2", "Q1", "Q0")

# label, column, format, suffix; all read from the statements (no price). Checked with the price doubled where it matters.
# Percentages (`Accruals`, `SBC_to_Revenue`, `Equity_to_Assets`, `FCF_Positive_Share`) are stored in % points in parquet.
GATES = (
    ("Beneish M-score (manipulation; > -1.78 is the danger zone)", "Beneish_M", ".2f", ""),
    ("Altman Z (book-equity form in this pipeline; low = distress)", "Altman_Z", ".2f", ""),
    ("Accruals (net income less cash, / assets)", "Accruals", "+.1f", "%"),
    ("FCF conversion (free cash / net income)", "FCF_Conversion", ".2f", "x"),
    ("Years with positive free cash flow", "FCF_Positive_Share", ".0f", "%"),
    ("Net debt / EBIT", "NetDebt_to_EBIT", ".2f", "x"),
    ("Interest coverage (EBIT / interest)", "Interest_Coverage", ".1f", "x"),
    ("Equity / assets", "Equity_to_Assets", ".1f", "%"),
    ("SBC / revenue", "SBC_to_Revenue", ".1f", "%"),
)
# Only economics not already printed verbatim in `grading.value_input` (with explicit units).
ECONOMICS = (
    ("ROIC excluding goodwill", "ROIC_Ex_Goodwill", ".1f", "%"),
    ("Gross margin, standard deviation", "Gross_Margin_StdDev", ".2f", " pp"),
    ("Per-share growth used by Quality (nominal, US-inflation terms, R²-shrunk)", "Per_Share_Compounding", "+.1f", "%/yr"),
    ("Revenue per share, CAGR (nominal, US-inflation terms)", "Revenue_Per_Share_CAGR", "+.1f", "%/yr"),
    ("Owner earnings per share, real trend (x adj. R²)", "Owner_Trend", "+.1f", "%/yr"),
    ("Share count, yearly reduction rate", "Share_Reduction_Rate", "+.2f", "%/yr"),
)
TEXT_FLAGS = (("Data_Suspect", "Suspect_Reasons"), ("Accounting_Flag", "Accounting_Reasons"))


def _num(v) -> float:
    out = pd.to_numeric(v, errors="coerce")
    return float(out) if pd.notna(out) else math.nan


def _fmt(v: float, spec: str, suffix: str = "") -> str:
    return "n/a" if math.isnan(v) else f"{v:{spec}}{suffix}"


def load_rows(tickers: list[str], set_name: str) -> pd.DataFrame:
    path = ROOT / "data" / f"ranked_{set_name}.parquet"
    if not path.exists():
        sys.exit(f"{path} not found: run the pipeline for this set first (the skill never runs it).")
    return pd.read_parquet(path, filters=[("Ticker", "in", tickers)])


def findings(ticker: str) -> tuple[pd.Series | None, dict]:
    grades = grading.load(ROOT / "data" / "grades.parquet")
    checks = grading.load_checks(ROOT / "data" / "checks.parquet")
    g = grades[grades["Ticker"] == ticker]
    c = checks[checks["Ticker"] == ticker] if not checks.empty else checks
    by_kind = {k: c[c["Kind"] == k].iloc[-1] for k in grading.CHECK_KINDS if not c.empty and (c["Kind"] == k).any()}
    return (None if g.empty else g.iloc[-1]), by_kind


def with_findings(row: pd.Series, grade, checks: dict) -> pd.Series:
    """The row with the fields `intrinsic.facts` reads from the report's attach step."""
    extra = {"Grade_Moat": _num(grade.get("Moat")) if grade is not None else math.nan,
             "Grade_Mgmt": _num(grade.get("Management")) if grade is not None else math.nan}  # fmt: skip
    e = checks.get(grading.EARNINGS)
    extra["Check_Earnings_Normal_Owner_Earnings"] = _num(e.get("Normal_Owner_Earnings")) if e is not None else math.nan
    extra["Check_Earnings_Topics"] = e.get("Topics") if e is not None else None
    return pd.concat([row, pd.Series(extra)])


def per_share_record(row: pd.Series) -> list[str]:
    out = ["| Period | End | Owner earnings, $m | Shares, m | OE per share, $ |", "|---|---|---|---|---|"]
    for p in PERIODS:
        oe, sh = _num(row.get(f"Owner_Earnings_{p}")), _num(row.get(f"Ordinary Shares Number_{p}"))
        end = row.get(f"PeriodEnd_{p}")
        end = f"{pd.to_datetime(end):%Y-%m}" if pd.notna(pd.to_datetime(end, errors="coerce")) else ""
        if math.isnan(oe) and math.isnan(sh):
            continue
        ps = oe / sh if sh > 0 and not math.isnan(oe) else math.nan
        out.append(f"| {p} | {end} | {_fmt(oe / 1e6, ',.0f')} | {_fmt(sh / 1e6, ',.1f')} | {_fmt(ps, '.4g')} |")
    return out


def quarterly_block(row: pd.Series) -> list[str]:
    """Recent five-quarter trajectory (`Q4`..`Q0`, price-free) to surface intra-year inflections hidden inside TTM."""
    rows = []
    by_q: dict[str, tuple[float, float, pd.Timestamp]] = {}
    for q in QUARTERS:
        rev = _num(row.get(f"Total Revenue_{q}"))
        ptx = _num(row.get(f"Pretax Income_{q}"))
        ni = _num(row.get(f"Net Income_{q}"))
        unusual = _num(row.get(f"Total Unusual Items_{q}"))
        intr = _num(row.get(f"Interest Expense_{q}"))
        if all(math.isnan(v) for v in (rev, ptx, ni)):
            continue
        end = pd.to_datetime(row.get(f"PeriodEnd_{q}"), errors="coerce")
        end_s = f"{end:%Y-%m}" if pd.notna(end) else ""
        mg = ptx / rev * 100 if rev > 0 and not math.isnan(ptx) else math.nan
        rows.append(
            f"| {q} | {end_s} | {_fmt(rev / 1e6, ',.1f')} | {_fmt(ptx / 1e6, ',.1f')} | {_fmt(mg, '.1f')} "
            f"| {_fmt(ni / 1e6, ',.1f')} | {_fmt(unusual / 1e6, ',.1f')} | {_fmt(intr / 1e6, ',.1f')} |"
        )
        by_q[q] = (rev, ptx, end)
    if not rows:
        return []
    out = [
        "",
        "## Recent quarterly trajectory (Q4 to Q0, $m; price-free)",
        "| Quarter | End | Revenue, $m | Pretax, $m | Pretax margin, % | Net income, $m | Unusual, $m | Interest, $m |",
        "|---|---|---|---|---|---|---|---|",
        *rows,
    ]
    if "Q0" in by_q and "Q4" in by_q:
        r0, p0, d0 = by_q["Q0"]
        r4, p4, d4 = by_q["Q4"]
        yoy = pd.notna(d0) and pd.notna(d4) and 330 <= (d0 - d4).days <= 400
        tag = " YoY" if yoy else ""
        parts = []
        if r4 > 0 and not math.isnan(r0):
            parts.append(f"revenue {(r0 / r4 - 1) * 100:+.1f}%{tag}")
        if p4 > 0 and not math.isnan(p0):
            parts.append(f"pretax income {(p0 / p4 - 1) * 100:+.1f}%{tag}")
        if parts:
            label = "Latest quarter vs same quarter a year earlier (Q0 vs Q4)" if yoy else "Latest quarter vs Q4"
            out.append(f"- {label}: {', '.join(parts)}.")
    return out


def diagnostics_block(row: pd.Series) -> list[str]:
    """Pipeline accounting, inflation-basis and data-quality diagnostics (price-free)."""
    out = []
    std = row.get("Accounting_Standard")
    basis = row.get("Inflation_Basis")
    lease = row.get("Lease_Adjusted")
    meta = []
    if isinstance(std, str) and std.strip():
        meta.append(f"accounting standard: {std.strip().upper()}")
    if isinstance(basis, str) and basis.strip():
        b_note = "restated (IAS 29 hyperinflation)" if basis.strip() == "restated" else basis.strip()
        meta.append(f"inflation basis: {b_note}")
    if lease in (True, False):
        meta.append(f"lease-adjusted: {'yes' if lease else 'no'}")
    if meta:
        out.append("- Pipeline basis: " + "; ".join(meta))
    capex_est = row.get("CapEx_Estimated")
    if isinstance(capex_est, str) and capex_est.strip():
        out.append(f"- **CapEx estimated** by pipeline for periods: {capex_est.strip()} (verify against filings)")
    gap = _num(row.get("TTM_Check_Gap"))
    if not math.isnan(gap) and abs(gap) > 0.05:
        out.append(f"- **TTM check gap**: {gap * 100:+.1f}% between TTM and sum of quarters/annual (verify TTM)")
    sister = row.get("Share_Class_Sister")
    if isinstance(sister, str) and sister.strip():
        out.append(f"- Sister share class in universe: {sister.strip()}")
    shock_gm = _num(row.get("Shock_Gross_Margin"))
    if not math.isnan(shock_gm):
        shock_end = pd.to_datetime(row.get("Shock_PeriodEnd"), errors="coerce")
        when = f" ({shock_end:%Y-%m})" if pd.notna(shock_end) else ""
        out.append(f"- Inflation-shock gross margin{when}: {shock_gm:.1f}%")
    anom = grading.strip_prices(row.get("Anomaly_Notes")) if isinstance(row.get("Anomaly_Notes"), str) else ""
    if anom:
        out.append(f"- **Pipeline anomaly notes**: {anom}")
    if currency_suspect(row):
        out.append(
            f"- **Currency check**: the statements read as US dollars tagged {row.get('financialCurrency')}"
            " (`fx.statement_currency_suspect`). Confirm the annual report's presentation currency before any figure"
            " here; if it is USD, every $ figure is off by the exchange rate. Record the answer in"
            " `src/fq/lists/financial_currency.txt`."
        )
    return out


def currency_suspect(row: pd.Series) -> bool:
    """The pipeline's currency signal for a company not yet checked. Only the flag is printed: its ratio would give
    away the P/E."""
    if str(row.get("Ticker", "")).upper() in financial_currency_overrides():
        return False
    return fx.statement_currency_suspect(row.get("Net Income_TTM"), row.get("marketCap"), row.get("trailingPE"),
                                         row.get("Fin_Rate"))  # fmt: skip


def check_summary_lines(checks: dict) -> list[str]:
    """Structured summary of stored earnings and book checks (Pass, Tag, Headline, Why, and all Topic statuses)."""
    out = []
    for kind, label in ((grading.EARNINGS, "Earnings check"), (grading.BOOK, "Book check")):
        c = checks.get(kind)
        if c is None:
            if kind == grading.EARNINGS:
                out.append(f"- {label}: (no check)")
            continue
        try:
            topics = json.loads(c.get("Topics") or "[]")
        except (TypeError, ValueError):
            topics = []
        topic_str = "; ".join(
            f"{t.get('name')}: {t.get('status')}" for t in topics if isinstance(t, dict) and t.get("name")
        )
        tag = grading.strip_prices(c.get("Tag")) if isinstance(c.get("Tag"), str) else ""
        headline = grading.strip_prices(c.get("Headline")) if isinstance(c.get("Headline"), str) else ""
        parts = [f"pass {c.get('Pass')}"]
        if tag:
            parts.append(f"tag: {tag}")
        if topic_str:
            parts.append(topic_str)
        out.append(f"- {label}: " + " | ".join(parts))
        if headline:
            out.append(f"  - Headline: {headline}")
    return out


NAV_MODELS = frozenset({"holding", "bank", "insurer", "asset_heavy", "float"})  # NAV lens suggested
LOW_PARENT_SHARE = 0.7  # below this share of the consolidated business, group earnings may not measure the parent
DA_COLUMNS = (
    "Depreciation And Amortization",
    "Depreciation Amortization Depletion",
    "Depreciation",
    "Reconciled Depreciation",
)  # first one present per period; miners report the depletion form only


def _da(row: pd.Series, p: str) -> float:
    for c in DA_COLUMNS:
        v = _num(row.get(f"{c}_{p}"))
        if not math.isnan(v):
            return abs(v)
    return math.nan


def _pipeline_da(row: pd.Series, p: str) -> float:
    """The D&A the pipeline itself reads (`metrics.common._depreciation`: the first positive of `DA_CONCEPTS`)."""
    for c in DA_CONCEPTS:
        v = _num(row.get(f"{c}_{p}"))
        if v > 0:
            return v
    return math.nan


def fx_drift_sd(currency, spread: float, ppp: float) -> float:
    """Suggested uncertainty of the 15-year average FX drift, points a year (Dec 11, 2026): 0 for dollar statements,
    1 for a currency with no sovereign spread and a relative-PPP drift within 2 points, else 2. The analyst judges."""
    if currency == "USD":
        return 0.0
    calm = spread <= 0 and not math.isnan(ppp) and abs(ppp) <= 2
    return 1.0 if calm else 2.0


def ruin_prior(row: pd.Series, spread: float, spread_country: str | None = None) -> tuple[float, str]:
    """A starting point for `p_ruin_15y` (Dec 12, 2026), for the analyst to judge: the 15-year cumulative default rate
    of the credit grade the balance sheet resembles (S&P's default studies, `references/base-rates.md`), plus a
    state risk by the sovereign default spread (expropriation, capital controls, delisting). A heuristic, not a measurement."""
    nd, z = _num(row.get("NetDebt_to_EBIT")), _num(row.get("Altman_Z"))
    if row.get("Distress") == True or (not math.isnan(nd) and nd > 4):  # noqa: E712
        p, why = 0.20, "leverage like a B/BB issuer"
    elif not math.isnan(nd) and nd > 2:
        p, why = 0.10, "leverage like a BB issuer"
    elif (math.isnan(nd) or nd <= 0) and (math.isnan(z) or z >= 3):
        p, why = 0.02, "net cash, like an A issuer"
    else:
        p, why = 0.05, "moderate leverage, like a BBB issuer"
    where = spread_country or row.get("country")
    state = 0.05 if spread >= 3 else 0.03 if spread >= 1 else 0.02 if where in ("China", "Hong Kong") else 0.0
    if state:
        why += f"; state risk +{state:.0%} (default spread {spread:.2f}%, {where})"
    return round(p + state, 3), why


def _check_topics(checks: dict) -> dict[str, str]:
    e = checks.get(grading.EARNINGS)
    try:
        return {t["name"]: t["status"] for t in json.loads(e.get("Topics") or "[]")} if e is not None else {}
    except (TypeError, KeyError, ValueError):
        return {}


BOOM_MAX_IN_15 = 4  # a 5-year record may sit in a boom: its share of boom years is not a 15-year frequency


def suggest_cycle(per_share: list[float], margins: list[float]) -> dict | None:
    """A starting `cycle` block for the appraisal (Dec 15, 2026), from the distinct periods' owner earnings per share
    at today's count and their operating margins. Each period is tagged: boom above the mean margin, trough at or below
    halfway from the lowest margin to the median, normal between. A state is the mean of its periods (empty: the
    lowest, median or highest per-share figure). Years in 15 follow the record's shares, booms capped at
    `BOOM_MAX_IN_15`; the bear moves one boom and one normal year to trough. A suggestion: the analyst judges the
    frequency over 15 years and sets the capacity factor from the reports. None with fewer than 3 periods."""
    pairs = [(p, m) for p, m in zip(per_share, margins, strict=True) if not (math.isnan(p) or math.isnan(m))]
    if len(pairs) < 3:
        return None
    ms = pd.Series([m for _, m in pairs])
    ps = pd.Series([p for p, _ in pairs])
    mean, median, low = ms.mean(), ms.median(), ms.min()
    tag = ["boom" if m > mean else "trough" if m <= low + (median - low) / 2 else "normal" for _, m in pairs]
    fallback = {"trough": ps.min(), "normal": ps.median(), "boom": ps.max()}
    states = {s: float(pd.Series([p for (p, _), t in zip(pairs, tag, strict=True) if t == s] or [fallback[s]]).mean())
              for s in ("trough", "normal", "boom")}  # fmt: skip
    states["normal"] = min(max(states["normal"], states["trough"]), states["boom"])
    n = len(pairs)
    boom = min(round(15 * tag.count("boom") / n), BOOM_MAX_IN_15)
    trough = round(15 * tag.count("trough") / n)
    normal = 15 - boom - trough
    if normal < 0:
        trough, normal = trough + normal, 0
    bear = {"trough": trough + (boom > 0) + (normal > 0), "normal": normal - (normal > 0), "boom": boom - (boom > 0)}
    return {"states_ps_usd": {k: round(v, 4) for k, v in states.items()},
            "years_in_15": {"trough": trough, "normal": normal, "boom": boom},
            "bear_years_in_15": bear, "capacity_factor": 1.0,
            "capacity_source": "to confirm from the reports (volume, fleet or plant today against the record's)"}  # fmt: skip


def cycle_block(row: pd.Series, checks: dict, shares_m: float) -> tuple[list[str], float, dict | None]:
    """The skill's own reading of growth capex and the cycle; the pipeline is not changed (Dec 10, 2026, after HCC).

    Owner earnings should add back the capex that bought growth. Where the pipeline could not judge it, capex above
    D&A is shown as growth capex and added back: D&A stands in for maintenance, a proxy the analyst must judge (a new
    mine or plant raises D&A; inflation makes old D&A too low). The pipeline judges growth capex
    (`flows._organic_growth_capex`) for non-cyclical companies of `organic_capex_models` with a positive D&A
    (`DA_CONCEPTS`); its `Growth_Capex_Owner` is 0, not NaN, both when it found no growth and when it could not judge
    (Dec 11, 2026). So a 0 stands where it judged (replacing plant at today's prices is upkeep, not growth), and the
    add-back applies only to cyclicals, other models, or a period without D&A. Then the margin record and the
    through-cycle average at today's share
    count, for the analyst's reasoning on where the cycle stands and what 15 years of it may bring. Returns the lines
    and the through-cycle owner earnings per share (NaN when the block is not shown), and the suggested `cycle` block
    for the appraisal (`suggest_cycle`; None when the block is not shown).
    """
    if row.get("Business_Model") in NAV_MODELS or _num(row.get("Parent_Share")) < LOW_PARENT_SHARE:
        return [], math.nan, None  # group capex is not the parent's: the NAV lens reads these
    distinct = set(_row_years(row, "Owner_Earnings", list(PERIODS), "Y0"))
    eligible = row.get("Business_Model") in Settings().organic_capex_models and row.get("Cyclical") != True  # noqa: E712
    rows, adj, margins_distinct, pairs = [], [], [], []
    for p in PERIODS:
        oe, rev, ebit = (
            _num(row.get(f"Owner_Earnings_{p}")),
            _num(row.get(f"Total Revenue_{p}")),
            _num(row.get(f"EBIT_{p}")),
        )
        if math.isnan(oe):
            continue
        capex, da = abs(_num(row.get(f"Capital Expenditure_{p}"))), _da(row, p)
        added = _num(row.get(f"Growth_Capex_Owner_{p}"))
        added = 0.0 if math.isnan(added) else added
        judged = eligible and _pipeline_da(row, p) > 0  # the pipeline's 0 is a finding, not a gap
        extra = (max(0.0, capex - da) if added == 0 and not judged and not (math.isnan(capex) or math.isnan(da))
                 else 0.0)  # fmt: skip
        mg = ebit / rev * 100 if rev > 0 else math.nan
        in_avg = p in distinct
        rows.append((p, rev, mg, capex, da, added, extra, oe + extra, in_avg))
        if in_avg:
            adj.append(oe + extra)
            pairs.append(((oe + extra) / 1e6 / shares_m if shares_m > 0 else math.nan, mg))
            if not math.isnan(mg):
                margins_distinct.append(mg)
    topics = _check_topics(checks)
    cyclical = row.get("Cyclical") == True or topics.get("Cycle") not in (None, "ok")  # noqa: E712
    adds = any(r[6] > 0 for r in rows)  # the skill changes the pipeline's owner earnings somewhere
    if not rows or not (cyclical or adds):
        return [], math.nan, None
    m = 1e6
    lines = ["", "## Cycle and growth capex (the skill's reading; the pipeline is unchanged)",
             "| Period | Revenue, $m | Operating margin, % | Capex, $m | D&A, $m | Growth capex the pipeline added, $m | Capex above D&A added here, $m | Owner earnings, adjusted, $m | Per share now, $ |",
             "|---|---|---|---|---|---|---|---|---|"]  # fmt: skip
    skipped_y0 = False
    for p, rev, mg, capex, da, added, extra, a, in_avg in rows:
        tag = p if in_avg else f"{p}*"
        skipped_y0 = skipped_y0 or not in_avg
        lines.append(f"| {tag} | {_fmt(rev / m, ',.0f')} | {_fmt(mg, '.1f')} | {_fmt(capex / m, ',.0f')} | {_fmt(da / m, ',.0f')} "
                     f"| {added / m:,.0f} | {extra / m:,.0f} | {a / m:,.0f} | {_fmt(a / m / shares_m if shares_m > 0 else math.nan, '.3g')} |")  # fmt: skip
    if skipped_y0:
        lines.append("*(Y0* excluded from the summary averages below because TTM overlaps most of its quarters.)*")
    s = pd.Series(adj, dtype=float) / m
    margins = pd.Series(margins_distinct, dtype=float)
    ps = lambda v: _fmt(v / shares_m if shares_m > 0 else math.nan, ".3g")  # noqa: E731
    e = checks.get(grading.EARNINGS)
    check_margin = _num(e.get("Normal_Margin")) if e is not None else math.nan
    now = margins.iloc[-1] if not margins.empty else math.nan
    lines += [f"- Adjusted owner earnings over distinct periods (n={len(s)}): mean {s.mean():,.0f} $m (${ps(s.mean())}/share now), "
              f"median {s.median():,.0f} $m (${ps(s.median())}), low {s.min():,.0f}, high {s.max():,.0f}",
              f"- Operating margin over distinct periods: mean {_fmt(margins.mean(), '.1f')}%, median {_fmt(margins.median(), '.1f')}%, "
              f"range {_fmt(margins.min(), '.1f')}% to {_fmt(margins.max(), '.1f')}%; latest {_fmt(now, '.1f')}% "
              f"(rank {int((margins <= now).sum())} of {len(margins)}, 1 = lowest)",
              f"- Earnings check's normal operating margin (AI estimate): {_fmt(check_margin, '.1f')}{'' if math.isnan(check_margin) else '%'}",
              f"- Cyclical flag: {bool(row.get('Cyclical'))}; earnings check's cycle topic: {topics.get('Cycle', 'n/a')}",
              "- Capacity: a record taken before a capacity step (a new mine, plant or fleet) understates today's normal "
              "level; one taken mostly in a boom overstates it. Read the dividend long record for past booms (specials).",
              "- **Write the cycle reasoning** (SKILL.md, step 2b): where the cycle stands today, what 15 years of it "
              "may bring, and the start you choose from it."]  # fmt: skip
    suggestion = suggest_cycle([p for p, _ in pairs], [m for _, m in pairs])
    if suggestion is not None:
        st, yr = suggestion["states_ps_usd"], suggestion["years_in_15"]
        lines += [f"- Cycle mix suggested (tags by margin: boom above the mean, trough at or below halfway from the "
                  f"lowest to the median): trough ${st['trough']:.3g}, normal ${st['normal']:.3g}, boom "
                  f"${st['boom']:.3g} a share at the record's capacity; years in 15: {yr['trough']} / {yr['normal']} / "
                  f"{yr['boom']} (booms capped at {BOOM_MAX_IN_15}); bear {suggestion['bear_years_in_15']['trough']} / "
                  f"{suggestion['bear_years_in_15']['normal']} / {suggestion['bear_years_in_15']['boom']}. "
                  "Judge the frequency over 15 years and set `capacity_factor` (today's capacity / the record's "
                  "average) from the reports; the `cycle` block is in the JSON below."]  # fmt: skip
    return lines, s.mean(), suggestion


def nav_lens_reasons(row: pd.Series, checks: dict) -> list[str]:
    """Why the NAV lens should be written alongside (or instead of) earnings; empty when earnings suffice."""
    out = []
    if row.get("Business_Model") in NAV_MODELS:
        out.append(f"measured as `{row.get('Business_Model')}`: its value compounds in net assets")
    share = _num(row.get("Parent_Share"))
    if share < LOW_PARENT_SHARE:
        out.append(
            f"holders own {share:.0%} of the consolidated business: group earnings, debt and capex are not the parent's"
        )
    e = checks.get(grading.EARNINGS)
    if e is not None and e.get("Pass") == False:  # noqa: E712
        try:
            topics = {t["name"]: t["status"] for t in json.loads(e.get("Topics") or "[]")}
        except (TypeError, KeyError, ValueError):
            topics = {}
        if topics.get("One-offs and accounting") == "fail":
            out.append("the earnings check failed on accounting: the statements' earnings may not be the economic ones")
    return out


def _common(row: pd.Series, p: str) -> float:
    """Common equity (preferred out) for period `p`, falling back to stockholders' equity."""
    v = _num(row.get(f"Common Stock Equity_{p}"))
    return v if not math.isnan(v) else _num(row.get(f"Stockholders Equity_{p}"))


def book_record(row: pd.Series) -> list[str]:
    out = ["| Period | End | Common equity, $m | Book / share, $ | Tangible book / share, $ |", "|---|---|---|---|---|"]
    for p in PERIODS:
        eq, sh = _common(row, p), _num(row.get(f"Ordinary Shares Number_{p}"))
        tb = _num(row.get(f"Tangible Book Value_{p}"))
        if math.isnan(eq) or not sh > 0:
            continue
        end = pd.to_datetime(row.get(f"PeriodEnd_{p}"), errors="coerce")
        end = f"{end:%Y-%m}" if pd.notna(end) else ""
        out.append(f"| {p} | {end} | {eq / 1e6:,.0f} | {eq / sh:.4g} | {_fmt(tb / sh, '.4g')} |")
    return out


ANNUAL = tuple(p for p in _CFG.chronological if p != "TTM")
NCAV_RECOVERY = 0.67  # Graham's two-thirds of net current assets: what a liquidation of the current assets yields
TANGIBLE_RECOVERY = 0.33  # else a third of tangible book: plant sells far below its carrying value
RECURRING_CHARGES = 3  # years of 5 with charges booked as unusual: they are operating costs (Tyco)
CHARGE_MATERIAL = 0.005  # a charge counts from 0.5% of that year's revenue


def _latest(row: pd.Series, concept: str) -> float:
    """The newest balance-sheet figure: TTM when stored, else Y0."""
    for p in ("TTM", "Y0"):
        v = _num(row.get(f"{concept}_{p}"))
        if not math.isnan(v):
            return v
    return math.nan


def asset_backing(row: pd.Series, shares_m: float) -> dict[str, float]:
    """Price-free asset anchors per share in USD (Dec 13, 2026, after the IRR framework's Graham screens): net current
    asset value (current assets less all liabilities and preferred stock, plant counted at nothing), tangible book, and
    the suggested liquidation value for `ruin_recovery_ps_usd`. What a holder recovers in a ruin is set by the assets,
    not by the price, so the recovery is written per share and the reveal turns it into a share of the price."""
    if not shares_m > 0:
        return {"ncav_ps": math.nan, "tangible_ps": math.nan, "recovery_ps": math.nan}
    ca, tl = _latest(row, "Current Assets"), _latest(row, "Total Liabilities Net Minority Interest")
    pref = _latest(row, "Preferred Stock")
    pref = 0.0 if math.isnan(pref) else abs(pref)
    ncav = (ca - tl - pref) / 1e6 / shares_m if not (math.isnan(ca) or math.isnan(tl)) else math.nan
    tb = _latest(row, "Tangible Book Value") / 1e6 / shares_m
    if row.get("Business_Model") in NAV_MODELS:  # no current/non-current split worth the name: tangible book only
        ncav = math.nan
    if ncav > 0:
        rec = NCAV_RECOVERY * ncav
    elif tb > 0:
        rec = TANGIBLE_RECOVERY * tb
    else:
        rec = 0.0
    return {"ncav_ps": ncav, "tangible_ps": tb, "recovery_ps": round(rec, 4)}


def buyback_share(row: pd.Series) -> float:
    """Gross buybacks / owner earnings over the annual record (NaN without a positive record). The reveal passes it to
    the engine, so a case that folded its buybacks into `g` does not count that cash again as retained (Dec 14, 2026)."""
    rep = [abs(_num(row.get(f"Repurchase Of Capital Stock_{p}"))) for p in ANNUAL]
    oe = [_num(row.get(f"Owner_Earnings_{p}")) for p in ANNUAL]
    pairs = [(r, o) for r, o in zip(rep, oe, strict=True) if not (math.isnan(r) or math.isnan(o))]
    total = sum(o for _, o in pairs)
    return sum(r for r, _ in pairs) / total if pairs and total > 0 else math.nan


def cash_kept(row: pd.Series, mgmt: float) -> float:
    """The share of surplus or retained cash a holder is credited (the dossier's surplus-cash rule, shared with the
    reveal's retained cash): `intrinsic.SURPLUS_COUNTED` with management >= `intrinsic.GOOD_MGMT`, none below it, none
    for NAV models, lenders, and `client_cash` (their cash is inside NAV, or clients')."""
    if (
        row.get("Business_Model") in NAV_MODELS
        or row.get("Business_Model") in intrinsic.LENDERS
        or row.get("Business_Model") == "client_cash"
    ):
        return 0.0
    return intrinsic.SURPLUS_COUNTED if mgmt >= intrinsic.GOOD_MGMT else 0.0


def earnings_quality_block(row: pd.Series, shares_m: float) -> list[str]:
    """Audits the IRR framework names (Buffett's letters, the Tyco and Trane cases; Dec 13, 2026), price-free: charges
    booked as unusual year after year, buybacks that only offset dilution, and pension obligations that act as debt."""
    out = ["", "## Earnings quality (annual record, $m; price-free)"]
    unusual = {p: _num(row.get(f"Total Unusual Items_{p}")) for p in ANNUAL}
    shown = {p: v for p, v in unusual.items() if not math.isnan(v)}
    if shown:
        rev = {p: _num(row.get(f"Total Revenue_{p}")) for p in shown}
        charges = [v for p, v in shown.items() if v < 0 and not (rev[p] > 0 and -v < CHARGE_MATERIAL * rev[p])]
        out.append("- Unusual items by year: " + ", ".join(f"{p} {v / 1e6:,.1f}" for p, v in shown.items()))
        if len(charges) >= RECURRING_CHARGES:
            avg = sum(charges) / len(shown) / 1e6
            ps = f" (${avg / shares_m:.4g}/share)" if shares_m > 0 else ""
            out.append(f"  - **Material charges in {len(charges)} of {len(shown)} years**: treat them as operating costs; their "
                       f"average over the record, {avg:,.1f} $m a year{ps}, comes off the start (say so in `lens_notes`)")  # fmt: skip
    counts = [c for c in (_num(row.get(f"Ordinary Shares Number_{p}")) for p in ANNUAL) if c > 0]
    s_old, s_new = (counts[0], counts[-1]) if len(counts) >= 2 else (math.nan, math.nan)
    spent = buyback_share(row)
    if not math.isnan(spent):
        change = (s_new / s_old - 1) * 100 if s_old > 0 and s_new > 0 else math.nan
        out.append(f"- Gross buybacks / owner earnings over the record: {spent:.0%}; share count over the record: "
                   f"{_fmt(change, '+.1f', '%')}")  # fmt: skip
        if spent >= 0.15 and not math.isnan(change) and change > -1.0:
            out.append("  - **Buybacks without a falling count**: the spend offsets stock pay or issuance; it is not a "
                       "return to holders (business gate, capital allocation)")  # fmt: skip
    pension = _latest(row, "Non Current Pension And Other Postretirement Benefit Plans")
    if pension > 0:
        ps = f" (${pension / 1e6 / shares_m:.4g}/share)" if shares_m > 0 else ""
        out.append(f"- Pension and retiree obligations on the balance sheet: {pension / 1e6:,.0f} $m{ps}: debt-like; "
                   "check the assumed return on plan assets in the report")  # fmt: skip
    return out if len(out) > 2 else []


def book_check_anchors(b: dict | pd.Series | None, shares_m: float) -> dict[str, float]:
    """The NAV lens's bear start and ruin recovery from the book check, per share in USD (Dec 14, 2026).

    The bear case is a business that survives a bad decade: going-concern NAV less the check's haircuts once more
    (going concern - (book - going concern)), never below the "if closed" figure and never above book. The "if closed"
    figure is the liquidation (for a bank, the run), which is the ruin case, so it is the ruin recovery. NaN when the
    check lacks the figures."""
    nan = {"bear_ps": math.nan, "recovery_ps": math.nan}
    if b is None or not shares_m > 0:
        return nan
    low, base, book = (_num(b.get(k)) / shares_m for k in ("NAV_Low", "NAV_Base", "Book"))
    if any(math.isnan(v) for v in (low, base, book)):
        return nan
    bear = base - max(book - base, 0.0)
    bear = min(max(bear, low), book)
    return {"bear_ps": round(bear, 4), "recovery_ps": round(max(low, 0.0), 4)}


def nav_block(row: pd.Series, checks: dict, shares_m: float) -> tuple[list[str], float]:
    """The net-asset side, every figure with its source; returns the lines and the suggested NAV per share."""
    lines = ["", "## Net asset value (the NAV lens)", *book_record(row),
             f"- Book value per share, yearly growth, ex-dividend (record; the anchor for `g*`): {_fmt(_num(row.get('Book_Per_Share_Compounding')), '+.1f')}%",
             f"- Book value per share plus dividends, yearly growth (record; a total return: do not use as `g*`, the payout is added separately): {_fmt(_num(row.get('NAV_Compounding')), '+.1f')}%",
             f"- Share of the consolidated business owned by holders (`Parent_Share`): {_fmt(_num(row.get('Parent_Share')), '.2f')}"]  # fmt: skip
    b = checks.get(grading.BOOK)
    suggested = math.nan
    if b is not None and shares_m > 0:
        per = {k: _num(b.get(k)) / shares_m for k in ("NAV_Low", "NAV_Base", "NAV_High", "Book")}
        lines += ["- Book check (AI estimate from the statements plus the model's own knowledge; NOT in the statements):",
                  f"  - net assets if closed ${_fmt(per['NAV_Low'], '.4g')}/share; going concern ${_fmt(per['NAV_Base'], '.4g')}; "
                  f"to a buyer of the assets ${_fmt(per['NAV_High'], '.4g')}; reported book ${_fmt(per['Book'], '.4g')}",
                  f"  - confidence {b.get('Confidence') or 'n/a'}; pass {b.get('Pass')}"]  # fmt: skip
        try:
            bridge = json.loads(b.get("Bridge") or "[]")
        except (TypeError, ValueError):
            bridge = []
        for item in bridge if isinstance(bridge, list) else []:
            if isinstance(item, dict):
                amt = _num(item.get("amount"))
                lines.append(
                    f"  - bridge: {item.get('item')}: {_fmt(amt, '+,.0f')} $m ({_fmt(amt / shares_m, '+.3g')}/share)"
                )
        anchors = book_check_anchors(b, shares_m)
        lines.append(
            f"- Bear start (the rule: going concern less the check's haircuts once more, floored at 'if closed', "
            f"at most book): ${_fmt(anchors['bear_ps'], '.4g')}/share; ruin recovery ('if closed'): "
            f"${_fmt(anchors['recovery_ps'], '.4g')}/share"
        )
        suggested = per["NAV_Base"]
    else:
        lines.append("- No book check stored: anchor NAV on reported book per share.")
        eq = _common(row, "TTM")
        eq = eq if not math.isnan(eq) else _common(row, "Y0")
        suggested = eq / 1e6 / shares_m if shares_m > 0 else math.nan
    return lines, suggested


# The statements as the pipeline's AI value passes saw them (`grading.value_input` until Dec 13, 2026, when the passes
# were removed and the dossier became its only reader). An allowlist of price-free columns: a new priced column cannot
# slip in (tested).
STATEMENT_FACTS = (
    ("Return on capital: trend, points", "ROIC_Trend", "+.1f"),
    ("Return on capital: variability", "ROIC_Variability", ".2f"),
    ("Owner earnings per share: yearly growth (nominal, US-inflation terms, R²-shrunk)", "Owner_Earnings_Compounding", "+.1f"),
    ("Owner earnings per share: smoothness (R², 1 = smooth)", "Owner_Smoothness", ".2f"),
    ("Share of earnings kept in the business", "Retention_Rate", ".2f"),
    ("Revenue growth a year, US dollars, %", "Revenue_Growth_USD", "+.1f"),
    ("Worst yearly change in revenue, %", "Revenue_Worst_Change", "+.1f"),
    ("Real revenue trend a year, %", "Revenue_Trend_Real", "+.1f"),
    ("Book value per share plus dividends, yearly growth, %", "NAV_Compounding", "+.1f"),
    ("Growth of total assets, %", "Asset_Growth", "+.1f"),
    ("Cost of debt, %", "Debt_Rate", ".1f"),
    ("Net debt, millions of US dollars (below zero = net cash)", "Net_Debt", "m"),
    ("Cash beyond what the business needs, millions of US dollars", "Excess_Cash", "m"),
    ("Debt, millions of US dollars", "Value_Debt", "m"),
    ("Preferred stock, millions of US dollars", "Value_Preferred", "m"),
    ("Share of the business that belongs to this company's holders", "Parent_Share", ".2f"),
    ("Operating margin now over its normal level", "Peak_Margin_Ratio", ".2f"),
    ("Dividend per share, yearly growth over 10 years, %", "DPS_Growth_10Y", "+.1f"),
    ("Dividend per share, yearly growth over 20 years, %", "DPS_Growth_20Y", "+.1f"),
    ("Home inflation, %", "Inflation_Local", ".1f"),
    ("US inflation, %", "Inflation_US", ".1f"),
)
STATEMENT_FLAGS = (
    ("Cyclical", "a cyclical business"),
    ("Peak_Margin", "margins near a peak"),
    ("Distress", "signs of financial distress"),
    ("Revenue_Decline", "revenue in decline"),
    ("Earnings_Collapse", "earnings have collapsed"),
    ("Spare_Cash_Doubtful", "part of the cash may not be spare"),
    ("ROIC_Norm_Declining", "return on capital falling"),
)


def _holders(row: pd.Series) -> list[str]:
    """The largest holders' names and stakes (never the value of a holding, which carries the price)."""
    try:
        rows = json.loads(row.get("Holders")) if isinstance(row.get("Holders"), str) else []
    except json.JSONDecodeError:
        return []
    out = []
    for h in rows[:8]:
        name = h.get("name") or h.get("holder") or h.get("Holder") if isinstance(h, dict) else None
        stake = next((_num(h[k]) for k in ("pct", "pctHeld", "stake") if k in h), math.nan) if name else math.nan
        if name:
            out.append(f"- {grading._clean_text(name)}" + (f": {stake:.2f}%" if not math.isnan(stake) else ""))
    return out


def statements_block(row: pd.Series) -> str:
    """The grade's input, the tables behind the earnings and the book, the payout, price-free facts and flags
    (`STATEMENT_FACTS`, `STATEMENT_FLAGS`) and the holders. Never a price (tested)."""
    cfg = Settings()
    out = [grading.grade_input(row, cfg)]
    for spec, title in ((grading.EARNINGS_LINES, "Behind the earnings, millions of US dollars"),
                        (grading.BOOK_LINES, "The balance sheet, millions of US dollars")):  # fmt: skip
        table = grading._period_table(row, cfg, spec, title)
        out += ["", table] if table else []
    paid = grading.payout_line(row, cfg)
    out += ["", "### What the owners were paid", f"- {paid}"] if paid else []
    facts = []
    for label, col, spec in STATEMENT_FACTS:
        v = _num(row.get(col))
        if not math.isnan(v):
            facts.append(f"- {label}: {v / 1e6:,.0f}" if spec == "m" else f"- {label}: {v:{spec}}")
    flags = [text for col, text in STATEMENT_FLAGS if row.get(col) == True]  # noqa: E712 - numpy bool
    out += ["", "### More figures computed from the statements", *facts] if facts else []
    out += ["", "### Warning flags", *[f"- {f}" for f in flags]] if flags else []
    held = _holders(row)
    out += ["", "### Largest holders", *held] if held else []
    return "\n".join(out).strip()


# Price-free columns of the universe; the yield percentiles (Owner, EPV, after-tax) carry the price and stay out.
QUALITY_PCTS = (
    ("Return quality (the scored ROIC blend)", "Pct_Return_Quality"),
    ("ROIC, normal level", "Pct_ROIC_Norm"),
    ("ROIC, steadiness", "Pct_ROIC_Variability"),
    ("ROIC, trend", "Pct_ROIC_Trend"),
    ("Return on incremental capital", "Pct_Incremental_ROIC"),
    ("Per-share growth", "Pct_Per_Share_Compounding"),
    ("Share count reduction", "Pct_Share_Reduction_Rate"),
    ("Gross profitability", "Pct_Gross_Profitability_Avg"),
    ("Gross margin steadiness", "Pct_Gross_Margin_StdDev"),
    ("Worst revenue year", "Pct_Revenue_Worst_Change"),
    ("FCF conversion", "Pct_FCF_Conversion"),
    ("Net debt / EBIT", "Pct_NetDebt_to_EBIT"),
    ("SBC / revenue", "Pct_SBC_to_Revenue"),
    ("Equity / assets", "Pct_Equity_to_Assets"),
)
BASE_RATES = (
    ("Per-share growth used by Quality, %/yr (real, R²-shrunk)", "Per_Share_Compounding"),
    ("Owner earnings per share, %/yr (real, R²-shrunk)", "Owner_Earnings_Compounding"),
    ("Revenue per share, CAGR %/yr (real)", "Revenue_Per_Share_CAGR"),
    ("ROIC, normal level, %", "ROIC_Norm"),
    ("Operating margin, average, %", "operatingMargins_Avg"),
)
# Stored in US-inflation nominal terms (`metrics.common.us_terms`); subtract `Inflation_US_Mean * 100` for real rates.
US_TERMS_GROWTH = frozenset({"Per_Share_Compounding", "Owner_Earnings_Compounding", "Revenue_Per_Share_CAGR"})
UNIVERSE_COLUMNS = ("Ticker", "industry", "sector", "Business_Model", "Rank_Group", "Quality_Score", "Quality_Rank",
                    "Inflation_US_Mean", *(c for _, c in QUALITY_PCTS), *(c for _, c in BASE_RATES))  # fmt: skip
MIN_PEERS = 15
ROIC_BAND = 5.0  # points either side, for "companies with a similar ROIC"


def load_universe(set_name: str = "benchmark") -> pd.DataFrame:
    """The benchmark universe, price-free columns only (an allowlist), for the outside view."""
    path = ROOT / "data" / f"ranked_{set_name}.parquet"
    if not path.exists():
        return pd.DataFrame(columns=list(UNIVERSE_COLUMNS))
    import pyarrow.parquet as pq

    have = set(pq.read_schema(path).names)
    return pd.read_parquet(path, columns=[c for c in UNIVERSE_COLUMNS if c in have])


def peers(row: pd.Series, universe: pd.DataFrame) -> tuple[pd.DataFrame, str]:
    """The company's industry in the same scoring group, or its sector when the industry has under `MIN_PEERS`."""
    same = universe[universe["Rank_Group"] == row.get("Rank_Group")] if "Rank_Group" in universe else universe
    for col in ("industry", "sector"):
        v = row.get(col)
        if isinstance(v, str) and col in same:
            hit = same[same[col] == v]
            if len(hit) >= MIN_PEERS:
                return hit, f"{col} {v}"
    return same, f"scoring group {row.get('Rank_Group')}"


def _dist(s: pd.Series) -> tuple[float, float, float, int]:
    s = pd.to_numeric(s, errors="coerce").dropna()
    if s.empty:
        return math.nan, math.nan, math.nan, 0
    q = s.quantile([0.1, 0.5, 0.9])
    return float(q.iloc[0]), float(q.iloc[1]), float(q.iloc[2]), len(s)


def _real_col(df: pd.DataFrame, col: str) -> pd.Series:
    """Column values in real terms: subtracts `Inflation_US_Mean * 100` for `US_TERMS_GROWTH` columns (which
    `fq.metrics.common.us_terms` stores in nominal US-inflation terms), leaving others untouched."""
    s = pd.to_numeric(df.get(col, pd.Series(dtype=float)), errors="coerce")
    if col in US_TERMS_GROWTH and "Inflation_US_Mean" in df:
        us_inf = pd.to_numeric(df["Inflation_US_Mean"], errors="coerce").fillna(0.0) * 100.0
        return s - us_inf
    return s


def _real_val(row: pd.Series, col: str) -> float:
    v = _num(row.get(col))
    if col in US_TERMS_GROWTH and not math.isnan(v):
        us_inf = _num(row.get("Inflation_US_Mean"))
        if not math.isnan(us_inf):
            return v - us_inf * 100.0
    return v


def outside_view_block(row: pd.Series, universe: pd.DataFrame) -> tuple[list[str], float]:
    """Where the company stands among its peers, and the base rates a 15-year case is checked against (user's choice,
    Dec 10, 2026). Price-free: `universe` holds `UNIVERSE_COLUMNS` only. Returns the lines and the peers' P90 of
    real per-share growth (NaN without peers)."""
    lines = ["", "## Outside view (benchmark universe, price-free)"]
    q_rank = _num(row.get("Quality_Rank"))
    q_n = (
        int(pd.to_numeric(universe["Quality_Rank"], errors="coerce").notna().sum()) if "Quality_Rank" in universe else 0
    )
    lines.append(f"- Quality score {_fmt(_num(row.get('Quality_Score')), '.1f')} / 100; Quality rank "
                 f"{_fmt(q_rank, '.0f')} of {q_n} ranked operating companies (scoring group: {row.get('Rank_Group')})")  # fmt: skip
    pcts = [f"{lab} {_fmt(_num(row.get(c)), '.0f')}" for lab, c in QUALITY_PCTS if not math.isnan(_num(row.get(c)))]
    if pcts:
        lines.append("- Percentile within its scoring group (100 = best on that criterion): " + "; ".join(pcts))
    group, label = peers(row, universe)
    roic = _num(row.get("ROIC_Norm"))
    similar = universe.iloc[0:0]
    if not math.isnan(roic) and {"ROIC_Norm", "Rank_Group"} <= set(universe.columns):
        near = (pd.to_numeric(universe["ROIC_Norm"], errors="coerce") - roic).abs() <= ROIC_BAND
        similar = universe[(universe["Rank_Group"] == row.get("Rank_Group")) & near]
    lines += [f"- Base rates, P10 / P50 / P90 (n). Peers: {label}; similar ROIC: {row.get('Rank_Group')} companies "
              f"with a normal ROIC within ±{ROIC_BAND:g} points of {_fmt(roic, '.1f')}%",
              "| Measure | This company | Peers P10 / P50 / P90 (n) | Similar ROIC P10 / P50 / P90 (n) |",
              "|---|---|---|---|"]  # fmt: skip
    p90_growth = math.nan
    for lab, c in BASE_RATES:
        a, b = _dist(_real_col(group, c)), _dist(_real_col(similar, c))
        if c == "Per_Share_Compounding":
            p90_growth = a[2]
        fmt = lambda d: f"{_fmt(d[0], '.1f')} / {_fmt(d[1], '.1f')} / {_fmt(d[2], '.1f')} ({d[3]})"  # noqa: E731
        lines.append(f"| {lab} | {_fmt(_real_val(row, c), '.1f')} | {fmt(a)} | {fmt(b)} |")
    pl = _num(row.get("Inflation_Local"))
    infl_note = f" (add home inflation ~{pl:.1f}%/yr when comparing nominal local `g1_5`)" if not math.isnan(pl) else ""
    lines += [f"- These records span about 5 years (the statement archive began Dec 4, 2026): they bound growth for "
              f"years 1–5, not 15. Growth base rates above are **real** (pipeline US-terms nominal minus historical US "
              f"inflation){infl_note}. A base-case real growth above the peers' P90 needs a stated runway (SKILL.md, step 4)."]  # fmt: skip
    return lines, p90_growth


SHARES_DRIFT = 0.10  # live share count this far from the pipeline's: re-base the per-share starts
SHARES_JUMP = 0.25  # this far: a split or a change of basis (as `intrinsic.SPLIT_JUMP`)


def live_facts(ticker: str) -> dict:
    """Price-free facts from Yahoo now (Dec 10, 2026, user's request: check what may have changed since the pipeline's
    fetch): splits, the share count, and the newest quarterly and annual report dates. Never the price or market cap.
    `error` is set when Yahoo cannot be reached; the dossier then says so and goes on."""
    try:
        import logging

        import yfinance as yf

        logging.getLogger("yfinance").setLevel(logging.ERROR)
        tk = yf.Ticker(ticker)
        splits = tk.splits
        out = {
            "splits": [(pd.Timestamp(d).tz_localize(None), float(r)) for d, r in splits.items()] if len(splits) else [],
            "shares": _num(tk.fast_info.get("shares")),
            "error": None,
        }
        for key, frame in (("latest_quarter", "quarterly_balance_sheet"), ("latest_annual", "balance_sheet")):
            try:
                cols = getattr(tk, frame).columns
                out[key] = max(pd.to_datetime(cols)) if len(cols) else pd.NaT
            except Exception:
                out[key] = pd.NaT
        return out
    except Exception as e:  # network, Yahoo changes: never fatal
        return {"splits": [], "shares": math.nan, "latest_quarter": pd.NaT, "latest_annual": pd.NaT, "error": str(e)}


def _date(v) -> pd.Timestamp:
    d = pd.to_datetime(v, errors="coerce")
    return d.tz_localize(None) if pd.notna(d) and d.tzinfo else d


def report_clock_lines(row: pd.Series, live_quarter=None, today=None) -> tuple[list[str], list[str]]:
    """The report clock (`clock.py`): the newest period held and, when a later period's report has probably been
    published without reaching the pipeline or Yahoo, a flag that asks for the search of SKILL.md step 1c."""
    latest = clock.latest_held(row, live_quarter)
    if pd.isna(latest):
        return [], []
    months = clock.cadence_months(row)
    out = clock.probably_out(latest, months, today)
    line = (f"- Newest period held: {latest:%Y-%m-%d} ({'quarterly' if months == 3 else 'half-yearly'} reporting "
            f"assumed); since the record (step 1c) starts after it")  # fmt: skip
    if pd.isna(out):
        return [line], []
    return [line], [f"the report for the period ended {out:%Y-%m-%d} has probably been published (period end + "
                    f"{clock.REPORT_LAG_DAYS} days has passed) but is not in the pipeline or on Yahoo: search its results, "
                    "the dividend declared and the outlook (step 1c), and use it"]  # fmt: skip


def wht_residence_flag(ticker: str, hq_country) -> str | None:
    """Withholding is levied by the payer's tax residence, not its headquarters. When `incorporation.txt` names a
    country whose statutory rate differs from the HQ's, and no ticker override in `lists/dividend_wht.txt` settles it,
    the rate is to be confirmed from the latest dividend announcement."""
    if not math.isnan(dividend_wht(ticker, None)):
        return None  # an issuer override already settles it
    residence = load_tax_residence().get(ticker.upper())
    if residence:  # confirmed from a dividend announcement (Dec 14, 2026)
        rate = dividend_wht("", residence)
        hq_rate = dividend_wht("", hq_country)
        if rate == hq_rate or (math.isnan(rate) and math.isnan(hq_rate)):
            return None
        return (f"withholding: the payer's tax residence is recorded as {residence} ({_fmt(rate, '.0f')}%, "
                f"`incorporation.txt`), not the headquarters' {hq_country} ({_fmt(hq_rate, '.0f')}%): use it for `wht_pct`")  # fmt: skip
    incorp = load_incorporation().get(ticker.upper())
    if not incorp:
        return None
    hq_rate, inc_rate = dividend_wht("", hq_country), dividend_wht("", incorp)
    if hq_rate == inc_rate or (math.isnan(hq_rate) and math.isnan(inc_rate)):
        return None
    return (f"withholding: incorporated in {incorp} ({_fmt(inc_rate, '.0f')}%), headquartered in {hq_country} "
            f"({_fmt(hq_rate, '.0f')}%). The payer's tax residence decides: confirm `wht_pct` from the latest dividend "
            "announcement and name the source in `lens_notes`")  # fmt: skip


INCORPORATION = Path(__file__).resolve().parents[1] / "incorporation.txt"


def _incorporation_lines(path: Path | None = None) -> dict[str, tuple[str, str]]:
    """Ticker -> (country of incorporation, tax residence for withholding or "") from `incorporation.txt`, whose lines
    read `TICKER  Country[; tax: Residence]  # source`."""
    path = path or INCORPORATION
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        entry = line.split("#")[0].strip()
        if entry:
            ticker, _, rest = entry.partition(" ")
            country, _, tax = rest.partition(";")
            tax = tax.strip()
            residence = tax.split(":", 1)[1].strip() if tax.lower().startswith("tax:") else ""
            out[ticker.upper()] = (country.strip(), residence)
    return out


def load_incorporation() -> dict[str, str]:
    """Ticker -> country of incorporation (the skill's `incorporation.txt`)."""
    return {t: c for t, (c, _) in _incorporation_lines().items()}


def load_tax_residence() -> dict[str, str]:
    """Ticker -> the payer's tax residence for withholding, where a dividend announcement confirmed it (Dec 14, 2026);
    the withholding rate keys on it, not on Yahoo's headquarters."""
    return {t: r for t, (_, r) in _incorporation_lines().items() if r}


def freshness_block(row: pd.Series, live: dict | None, grade) -> tuple[list[str], list[str]]:
    """What may have changed since the pipeline's fetch: the live facts against the stored ones. Returns the lines
    and the flags (each a thing to settle with Yahoo's figures or one of the allowed searches before appraising)."""
    lines = ["", "## Data freshness (Yahoo now against the pipeline's stored data; price-free)"]
    clock_lines, clock_flags = report_clock_lines(row, (live or {}).get("latest_quarter"))
    clock_lines = [*clock_lines, *[f"- **Flag:** {f}" for f in clock_flags]]
    if live is None:
        return [*lines, "- Live check skipped (`--offline`).", *clock_lines], clock_flags
    if live.get("error"):
        return [*lines, f"- Live check unavailable ({live['error'][:80]}); appraise on the stored data and say so.",
                *clock_lines], clock_flags  # fmt: skip
    flags = list(clock_flags)
    fetched, ttm_end, y0_end = (
        _date(row.get("Fetched_At")),
        _date(row.get("PeriodEnd_TTM")),
        _date(row.get("PeriodEnd_Y0")),
    )
    stored = intrinsic.newest_shares(row)
    live_m = live["shares"] / 1e6 if live["shares"] > 0 else math.nan
    recent = [(d, r) for d, r in live["splits"] if pd.notna(ttm_end) and d > ttm_end - pd.Timedelta(days=730)]
    lines.append(f"- Pipeline fetched {fetched:%Y-%m-%d}; its TTM ends {ttm_end:%Y-%m-%d}, its latest annual {y0_end:%Y-%m-%d}"
                 if pd.notna(fetched) and pd.notna(ttm_end) and pd.notna(y0_end) else "- Pipeline dates incomplete")  # fmt: skip
    lines.append(f"- Shares: statements {_fmt(stored, ',.1f')} m; Yahoo now {_fmt(live_m, ',.1f')} m")
    if recent:
        lines.append("- Splits in the last two years: " + "; ".join(f"{d:%Y-%m-%d} x{r:g}" for d, r in recent))
    for d, r in live["splits"]:
        if pd.notna(fetched) and d > fetched:
            flags.append(
                f"split x{r:g} on {d:%Y-%m-%d}, after the pipeline's fetch: its per-share figures are on the old basis"
            )
    gap = live_m / stored - 1 if stored > 0 and live_m > 0 else math.nan
    if not math.isnan(gap) and abs(gap) > SHARES_JUMP:
        flags.append(f"share count {gap:+.0%} against the statements: a split or a change of basis; per-share starts "
                     "must be re-based on Yahoo's count")  # fmt: skip
    elif not math.isnan(gap) and abs(gap) > SHARES_DRIFT:
        flags.append(f"share count {gap:+.0%} against the statements (issuance, buyback or merger): find out why, "
                     "and divide by today's count")  # fmt: skip
    for key, mine, what in (("latest_quarter", ttm_end, "quarter"), ("latest_annual", y0_end, "annual report")):
        newer = _date(live.get(key))  # tz-safe: Yahoo may return tz-aware columns
        if pd.notna(newer) and pd.notna(mine) and newer > mine + pd.Timedelta(days=20):
            flags.append(f"a newer {what} ({newer:%Y-%m-%d}) than the pipeline holds ({mine:%Y-%m-%d}): read its "
                         "headline figures (revenue, earnings, guidance) with a search")  # fmt: skip
    g_end = _date(grade.get("Y0_End")) if grade is not None else pd.NaT
    if pd.notna(g_end) and pd.notna(y0_end) and g_end < y0_end - pd.Timedelta(days=20):
        flags.append(f"the moat and management grade read the annual report to {g_end:%Y-%m-%d}, not the latest")
    lines += clock_lines[:1]
    lines += [f"- **Flag:** {f}" for f in flags] or ["- Consistent: nothing found that changed since the fetch."]
    if flags:
        lines.append("- Settle the flags first (Yahoo's figures above, then the allowed searches); state in "
                     "`lens_notes` which stored figures you replaced and with what.")  # fmt: skip
    return lines, flags


def pending(ticker: str, grade, checks: dict, nav_needed: bool) -> list[str]:
    """What the pipeline has not yet produced for `ticker`. Never a reason to stop (user, Dec 10, 2026): the verdict
    stands on what is there, and the memo names each missing piece and what it would settle."""
    out = []
    if grade is None:
        out.append(
            "moat and management grade (`fq grade`): the business gate rests on the statements, own knowledge and searches"
        )
    if grading.EARNINGS not in checks:
        out.append("earnings check: no AI normal year; the start is the record's normal level only")
    if grading.BOOK not in checks and nav_needed:
        out.append("book check: the NAV lens starts at reported book, with no named bridge items")
    return out


def dividend_record_block(row: pd.Series) -> list[str]:
    """Payment-level dividend resilience (specials stripped, 2009/2020/2015 recession falls, recent cuts), price-free."""
    if not (isinstance(row.get("DPS_Payments"), str) or isinstance(row.get("DPS_Payments_FX"), str)):
        return []
    try:
        rec = dividend_record.dividend_record(pd.DataFrame([row])).iloc[0]
    except Exception:
        return []
    unbroken = _num(rec.get("Dividend_Unbroken_Years"))
    if math.isnan(unbroken):
        return []
    whole = bool(rec.get("Dividend_Record_Whole"))
    g10 = _num(rec.get("Regular_DPS_Growth_10Y"))
    cut_now = bool(rec.get("Dividend_Cut_Recent"))
    fall = _num(rec.get("Recession_Dividend_Fall"))
    note = rec.get("Recession_Dividend_Note")
    covered, due = _num(rec.get("Recessions_Covered")), _num(rec.get("Recessions_Due"))
    lines = ["", "## Long dividend record (payment-level, specials stripped; price-free)"]
    lines.append(
        f"- Unbroken regular dividend years: {unbroken:.0f} ({'whole record' if whole else 'broken earlier'}); "
        f"10-year regular DPS growth: {_fmt(g10, '+.1f', '%/yr')}; recent 12m cut: {'YES' if cut_now else 'no'}"
    )
    if isinstance(note, str) and note.strip():
        lines.append(
            f"- Through recessions ({int(covered)} of {int(due)} covered): {note} "
            f"(worst fall {_fmt(fall, '+.0f', '%')})"
        )
    elif not math.isnan(due) and due > 0:
        lines.append(f"- Through recessions: 0 of {int(due)} covered (dividend history too short)")
    return lines


def _research_block(grade, checks: dict, ticker: str, compact: bool) -> str:
    """Stored AI research, price-free. In `compact` mode, omits `Report_1` and `Report_2` when `Synthesis` is
    present and the two passes agreed within <0.5 points (full reports are always saved to `.work/<T>_dossier.md`)."""
    if not compact or grade is None:
        return grading._research(grade, checks)
    has_syn = isinstance(grade.get("Synthesis"), str) and bool(grade["Synthesis"].strip())
    m1, m2 = _num(grade.get("Moat_1")), _num(grade.get("Moat_2"))
    g1, g2 = _num(grade.get("Mgmt_1")), _num(grade.get("Mgmt_2"))
    disagreed = (not math.isnan(m1) and not math.isnan(m2) and abs(m1 - m2) >= 0.5) or (
        not math.isnan(g1) and not math.isnan(g2) and abs(g1 - g2) >= 0.5
    )
    if not has_syn or disagreed:
        return grading._research(grade, checks)
    slim = grade.copy()
    slim["Report_1"] = ""
    slim["Report_2"] = ""
    note = (
        f"*(First and second grading reports omitted in compact output: passes agreed within <0.5; "
        f"full reports saved in `output/analyses/.work/{ticker}_dossier.md` or pass `--full`.)*"
    )
    return note + "\n\n" + grading._research(slim, checks)


def dossier(
    row: pd.Series,
    set_name: str,
    universe: pd.DataFrame | None = None,
    live: dict | None = None,
    compact: bool = False,
) -> str:
    ticker = row["Ticker"]
    grade, checks = findings(ticker)
    full = with_findings(row, grade, checks)
    f = intrinsic.facts(full)
    shares_m = intrinsic.newest_shares(row)
    normal_m = f["cap"]
    check_m = _num(full.get("Check_Earnings_Normal_Owner_Earnings"))
    record_m = intrinsic.facts(full.drop(labels=["Check_Earnings_Normal_Owner_Earnings"]))["cap"]
    nav_reasons = nav_lens_reasons(row, checks)
    nav_lines, nav_ps = nav_block(row, checks, shares_m)
    cycle_lines, cycle_m, cycle_mix = cycle_block(row, checks, shares_m)
    div_lines = dividend_record_block(row)
    universe = load_universe() if universe is None else universe
    outside_lines, peer_p90 = outside_view_block(row, universe)
    todo = pending(ticker, grade, checks, bool(nav_reasons))
    fresh_lines, fresh_flags = freshness_block(row, live, grade)
    country = row.get("country")
    wht = dividend_wht(ticker, country)
    wht_flag = wht_residence_flag(ticker, country)
    fresh_flags = [*fresh_flags, *([wht_flag] if wht_flag else [])]
    latest = clock.latest_held(row, (live or {}).get("latest_quarter"))
    out_end = clock.probably_out(latest, clock.cadence_months(row))
    eq_spread, spread_country = reveal.country_spread(row)
    default_spread = eq_spread / reveal.EQUITY_TO_DEBT_VOL
    pl, pu = _num(row.get("Inflation_Local")), _num(row.get("Inflation_US"))
    ppp = ((1 + pu / 100) / (1 + pl / 100) - 1) * 100 if not (math.isnan(pl) or math.isnan(pu)) else math.nan
    fx_sd = fx_drift_sd(row.get("financialCurrency"), default_spread, ppp)
    ruin_p, ruin_why = ruin_prior(row, default_spread, spread_country)
    backing = asset_backing(row, shares_m)
    anchors = book_check_anchors(checks.get(grading.BOOK), shares_m)
    recovery_basis = f"{NCAV_RECOVERY:g}x NCAV, else {TANGIBLE_RECOVERY:g}x tangible book"
    if anchors["recovery_ps"] == anchors["recovery_ps"]:  # a book check: its "if closed" NAV is the ruin's recovery
        backing["recovery_ps"] = anchors["recovery_ps"]
        recovery_basis = "the book check's 'if closed' NAV"
    quality_lines = earnings_quality_block(row, shares_m)
    name =row.get("shortName") if isinstance(row.get("shortName"), str) else ticker
    excess_m = _num(row.get("Excess_Cash")) / 1e6
    excess_ps = excess_m / shares_m if shares_m > 0 and excess_m > 0 else 0.0
    surplus_haircut = cash_kept(row, f["mgmt"])
    surplus_ps_suggested = round(excess_ps * surplus_haircut, 4) if excess_ps > 0 else 0.0

    q_lines = quarterly_block(row)
    diag_lines = diagnostics_block(row)
    check_lines = check_summary_lines(checks)
    lines = [f"# {name} ({ticker}): price-free dossier", "",
             f"Set: {set_name}. Country: {country}. Industry: {row.get('industry')}. Model: {row.get('Business_Model')}."
             f" Statements in {row.get('financialCurrency')}, shown in US dollars at today's rate.", "",
             *(["## Pending (not blocking: appraise on what is here and name these in the memo)",
                *[f"- {p}" for p in todo], ""] if todo else []),
             *fresh_lines[1:], "",
             "## Starting point (computed, price-free)",
             f"- Normal owner earnings, the record's normal level: {_fmt(record_m, ',.1f')} $m (${_fmt(record_m / shares_m if shares_m > 0 else math.nan, '.4g')}/share)",
             f"- Normal owner earnings, the earnings check's normal year (AI estimate; may draw on the model's memory): "
             f"{_fmt(check_m, ',.1f')} $m (${_fmt(check_m / shares_m if shares_m > 0 else math.nan, '.4g')}/share)",
             f"- Suggested start (the lower of the two, as the pipeline's own values use): ${_fmt(normal_m / shares_m if shares_m > 0 else math.nan, '.4g')}/share",
             f"- Excess cash (beyond operating needs): {_fmt(excess_m if excess_m > 0 else 0.0, ',.1f')} $m "
             f"(${excess_ps:.4g}/share; suggested terminal cushion ${surplus_ps_suggested:.4g}/share "
             f"after management haircut: 50% if mgmt >= {intrinsic.GOOD_MGMT:g}, 0% below, 0 for lenders/holdings)",
             f"- Shares now: {_fmt(shares_m, ',.2f')} m",
             f"- Moat {_fmt(f['moat'], '.2f')} / 5, management {_fmt(f['mgmt'], '.2f')} / 5"
             + ("" if grade is not None else " (not graded: defaults of 3)"),
             *check_lines,
             *(["", "**Write the NAV lens too** (`nav` in the appraisal; see SKILL.md):", *[f"- {r}" for r in nav_reasons]] if nav_reasons else []),
             *outside_lines,
             "", "## Cross-border frictions",
             f"- Statutory dividend withholding: {_fmt(wht, '.0f')}% (lists/dividend_wht.txt; before treaties)",
             *([f"- **Flag:** {wht_flag}"] if wht_flag else []),
             f"- Country equity spread over the US ({spread_country or 'US'}; default spread {default_spread:.2f}% × "
             f"{reveal.EQUITY_TO_DEBT_VOL:g}): {eq_spread:.2f}% (added to the reveal's bar and bear floor)",
             f"- Suggested FX drift uncertainty (`fx_drift_sd_pct`, sd of the 15-year average drift): {fx_sd:g} points",
             f"- Suggested ruin over 15 years (`p_ruin_15y`, a starting point to judge): {ruin_p:.0%} ({ruin_why})",
             f"- Asset backing per share: net current assets (Graham's NCAV, plant at nothing) ${_fmt(backing['ncav_ps'], '.4g')}; "
             f"tangible book ${_fmt(backing['tangible_ps'], '.4g')}; suggested recovery in a ruin "
             f"(`ruin_recovery_ps_usd`: {recovery_basis}; 0 for a VIE, "
             f"fraud or expropriation) ${backing['recovery_ps']:.4g}",
             f"- Inflation: home {_fmt(pl, '.1f')}%, US {_fmt(pu, '.1f')}%; relative-PPP drift of the home currency "
             f"against the dollar: {_fmt(ppp, '+.2f')}% a year (recent inflation; judge the 15-year figure)",
             "", "## Owner earnings per share, record", *per_share_record(row), *q_lines, *cycle_lines, *nav_lines, *div_lines, *quality_lines,
             "", "## Forensic gates", *[f"- {lab}: {_fmt(_num(row.get(c)), s, suf)}" for lab, c, s, suf in GATES]]  # fmt: skip
    if row.get("Distress") == True:  # noqa: E712
        lines.append("- **Distress flag set**")
    for flag, reasons in TEXT_FLAGS:
        if row.get(flag) == True:  # noqa: E712
            lines.append(f"- **{flag}**: {grading.strip_prices(row.get(reasons))}")
    review = grading.strip_prices(row.get("Model_Review")) if isinstance(row.get("Model_Review"), str) else ""
    if review:
        lines.append(f"- Model review: {review}")
    lines += diag_lines
    lines += [f"- Leverage haircuts in Quality: moderate above {Settings.leverage_haircut_operating_moderate:g}x, "
              f"severe above {Settings.leverage_haircut_operating_severe:g}x net debt / EBIT"]  # fmt: skip
    lines += ["", "## Economics (additional to statements below)", *[f"- {lab}: {_fmt(_num(row.get(c)), s, suf)}" for lab, c, s, suf in ECONOMICS]]
    lines += ["", "## Statements and facts", "", statements_block(row)]
    research = _research_block(grade, checks, ticker, compact=compact)
    lines += ["", "## Research already paid for (price talk removed)", "", research or "(none stored)"]
    lines += [
        "",
        "## For the appraisal file",
        "```json",
        json.dumps(
            {
                "ticker": ticker,
                "set": set_name,
                "us_inflation_pct": pu,
                "wht_pct": wht,
                "ppp_drift_suggested_pct": round(ppp, 2) if not math.isnan(ppp) else None,
                "fx_drift_sd_pct_suggested": fx_sd,
                "p_ruin_15y_suggested": ruin_p,
                "ruin_recovery_ps_usd_suggested": backing["recovery_ps"],
                "ncav_ps_usd": round(backing["ncav_ps"], 4) if backing["ncav_ps"] == backing["ncav_ps"] else None,
                "tangible_book_ps_usd": round(backing["tangible_ps"], 4)
                if backing["tangible_ps"] == backing["tangible_ps"]
                else None,
                "sovereign_spread_pct": round(eq_spread, 4),
                "spread_country": spread_country,
                "oe_ps0_usd_suggested": round(normal_m / shares_m, 6)
                if shares_m > 0 and normal_m == normal_m
                else None,
                "oe_ps0_usd_record": round(record_m / shares_m, 6)
                if shares_m > 0 and record_m == record_m
                else None,
                "oe_ps0_usd_through_cycle": round(cycle_m / shares_m, 6)
                if shares_m > 0 and cycle_m == cycle_m
                else None,
                "cycle_suggested": cycle_mix,
                "surplus_cash_ps_usd_suggested": surplus_ps_suggested,
                "nav_ps0_usd_suggested": round(nav_ps, 4) if nav_ps == nav_ps else None,
                "nav_bear_ps0_usd_suggested": anchors["bear_ps"] if anchors["bear_ps"] == anchors["bear_ps"] else None,
                "primary_lens_suggested": "both" if nav_reasons else "earnings",
                "pending": todo,
                "freshness_flags": fresh_flags,
                "latest_period_held": f"{latest:%Y-%m-%d}" if pd.notna(latest) else None,
                "next_period_probably_out": f"{out_end:%Y-%m-%d}" if pd.notna(out_end) else None,
                "peer_growth_p90_pct_real": round(peer_p90, 2) if peer_p90 == peer_p90 else None,
            },
            indent=1,
        ),  # fmt: skip
        "```",
    ]
    return "\n".join(str(x) for x in lines)


ANON = WORK / "anon"


def anon_code(ticker: str) -> str:
    """A code that names the company in the anonymous sheet: a salted hash, the salt kept on disk once."""
    import hashlib
    import secrets

    ANON.mkdir(parents=True, exist_ok=True)
    salt_path = ANON / ".salt"
    if not salt_path.exists():
        salt_path.write_text(secrets.token_hex(16), encoding="utf-8")
    salt = salt_path.read_text(encoding="utf-8").strip()
    return "C" + hashlib.sha256(f"{salt}:{ticker.upper()}".encode()).hexdigest()[:7].upper()


def _idx(v: float, base: float) -> str:
    return _fmt(v / base * 100 if base and base > 0 and not math.isnan(v) else math.nan, ".0f")


def anonymous_sheet(row: pd.Series, code: str, universe: pd.DataFrame) -> str:
    """The numbers step's input (Dec 12, 2026): ratios and indices only. No name, ticker, brand, report text, absolute
    size or date; per-share figures as indices (the record's normal owner earnings per share = 100). The appraiser who
    writes the cases from it cannot recall the company's price, because it does not know the company. Country,
    industry and model stay (withholding, inflation and the base rates need them): a reduction of identity, not a
    guarantee, which the leak diagnostic (`history.py leak --only anonymous`) measures."""
    ticker = row["Ticker"]
    grade, checks = findings(ticker)
    full = with_findings(row, grade, checks)
    f = intrinsic.facts(full)
    shares = intrinsic.newest_shares(row) * 1e6
    record = intrinsic.facts(full.drop(labels=["Check_Earnings_Normal_Owner_Earnings"]))["cap"] * 1e6
    check = _num(full.get("Check_Earnings_Normal_Owner_Earnings")) * 1e6
    base_ps = record / shares if shares > 0 else math.nan
    _, cycle_m, cycle_mix = cycle_block(row, checks, shares / 1e6)
    lines = [f"# Company {code}: anonymous numbers sheet", "",
             f"Country: {row.get('country')}. Industry: {row.get('industry')}. Model: {row.get('Business_Model')}. "
             f"Cyclical flag: {bool(row.get('Cyclical'))}.", "",
             "Per-share figures are indices: the record's normal owner earnings per share = 100. Ratios are in %.", "",
             "## Starting points (index)",
             "- Record's normal level: 100",
             f"- Earnings check's normal year (AI estimate): {_idx(check / shares if shares > 0 else math.nan, base_ps)}",
             f"- Through-cycle mean after growth capex: {_idx(cycle_m * 1e6 / shares if shares > 0 else math.nan, base_ps)}",
             *([f"- Cycle mix suggested (index): trough {_idx(cycle_mix['states_ps_usd']['trough'], base_ps)}, normal "
                f"{_idx(cycle_mix['states_ps_usd']['normal'], base_ps)}, boom {_idx(cycle_mix['states_ps_usd']['boom'], base_ps)}; "
                f"years in 15 (trough / normal / boom): base {'/'.join(str(cycle_mix['years_in_15'][k]) for k in ('trough', 'normal', 'boom'))}, "
                f"bear {'/'.join(str(cycle_mix['bear_years_in_15'][k]) for k in ('trough', 'normal', 'boom'))}. A cyclical "
                "starts at the mix, not at the median year; write your `cycle` (states as indices) in the JSON."]
               if cycle_mix else []),
             "", "## Record by period (oldest first)",
             "| Period | OE / share | Revenue / share | Book / share | Gross margin | Operating margin | Dividends / OE | Buybacks / OE |",
             "|---|---|---|---|---|---|---|---|"]  # fmt: skip
    for per in PERIODS:
        oe, sh = _num(row.get(f"Owner_Earnings_{per}")), _num(row.get(f"Ordinary Shares Number_{per}"))
        if math.isnan(oe) or not sh > 0:
            continue
        rev, gp, ebit = (_num(row.get(f"{c}_{per}")) for c in ("Total Revenue", "Gross Profit", "EBIT"))
        div, bb = (abs(_num(row.get(f"{c}_{per}"))) for c in ("Cash Dividends Paid", "Repurchase Of Capital Stock"))
        eq = _common(row, per)
        pct = lambda a, b: _fmt(a / b * 100 if b and b > 0 and not math.isnan(a) else math.nan, ".0f")  # noqa: E731
        lines.append(f"| {per} | {_idx(oe / sh, base_ps)} | {_idx(rev / sh, base_ps)} | {_idx(eq / sh, base_ps)} "
                     f"| {pct(gp, rev)} | {pct(ebit, rev)} | {pct(div, oe)} | {pct(bb, oe)} |")  # fmt: skip
    lines += ["", "## Economics and forensic ratios",
              *[f"- {lab}: {_fmt(_num(row.get(c)), sp, suf)}" for lab, c, sp, suf in (*ECONOMICS, *GATES)],
              f"- Owner earnings per share: smoothness (R², 1 = smooth): {_fmt(_num(row.get('Owner_Smoothness')), '.2f')}",
              f"- ROIC, normal level: {_fmt(_num(row.get('ROIC_Norm')), '.1f', '%')}",
              f"- Return on incremental capital: {_fmt(_num(row.get('Incremental_ROIC')), '.1f', '%')}",
              f"- Book value per share, yearly growth, ex-dividend: {_fmt(_num(row.get('Book_Per_Share_Compounding')), '+.1f', '%')}",
              f"- Moat {_fmt(f['moat'], '.2f')} / 5, management {_fmt(f['mgmt'], '.2f')} / 5"
              + ("" if grade is not None else " (not graded)"),
              f"- Held by insiders: {_fmt(_num(row.get('heldPercentInsiders')) * 100, '.0f', '%')}"]  # fmt: skip
    e = checks.get(grading.EARNINGS)
    if e is not None:
        lines.append(f"- Earnings check: pass {e.get('Pass')}; topics: "
                     + "; ".join(f"{k}: {v}" for k, v in _check_topics(checks).items()))  # fmt: skip
    b = checks.get(grading.BOOK)
    if b is not None and shares > 0:
        book = _num(b.get("Book"))
        lines.append(f"- Book check (reported book = 100): if closed {_idx(_num(b.get('NAV_Low')), book)}, going "
                     f"concern {_idx(_num(b.get('NAV_Base')), book)}, to a buyer {_idx(_num(b.get('NAV_High')), book)}; "
                     f"pass {b.get('Pass')}")  # fmt: skip
    rec_lines = dividend_record_block(row)
    lines += [x for x in rec_lines if not x.startswith("- Through recessions")]
    outside, peer_p90 = outside_view_block(row, universe)
    country = row.get("country")
    pl, pu = _num(row.get("Inflation_Local")), _num(row.get("Inflation_US"))
    ppp = ((1 + pu / 100) / (1 + pl / 100) - 1) * 100 if not (math.isnan(pl) or math.isnan(pu)) else math.nan
    eq_spread, spread_country = reveal.country_spread(row)
    lines += [*outside, "", "## Cross-border",
              f"- Inflation: home {_fmt(pl, '.1f')}%, US {_fmt(pu, '.1f')}%; relative-PPP drift {_fmt(ppp, '+.2f')}%/yr",
              f"- Country equity spread over the US ({spread_country or 'US'}): {eq_spread:.2f}%; statutory withholding {_fmt(dividend_wht(ticker, country), '.0f')}%",
              "", "## Your task",
              f"Write `output/analyses/.work/anon/{code}_numbers.json` and nothing else. Read no other file and search "
              "nothing: the point is that you do not know which company this is. If you believe you recognise it, say "
              "so in `notes` and name it.",
              "```json",
              json.dumps({"code": code, "written_at": "<ISO time>", "start_index": 100,
                          "cases": {k: {"g1_5": 0, "g6_10": 0, "g11_15": 0, "payout": 0.5, "buyback": 0.0,
                                        "exit_multiple": 12} for k in ("bear", "base", "bull")},
                          "peer_growth_p90_pct_real": round(peer_p90, 2) if peer_p90 == peer_p90 else None,
                          **({"cycle": {"states_index": {k: round(v / base_ps * 100) if base_ps > 0 else None
                                                         for k, v in cycle_mix["states_ps_usd"].items()},
                                        "years_in_15": cycle_mix["years_in_15"],
                                        "bear_years_in_15": cycle_mix["bear_years_in_15"]}} if cycle_mix else {}),
                          "notes": "the start chosen and why; the cases' reasoning; any recognition"}, indent=1),
              "```",
              "Rules: SKILL.md step 4 (growth nominal in the home currency, per share before buybacks; payout and "
              "buyback as fractions of owner earnings; exit = price / owner earnings in year 15, 10-12 for slow "
              "growers, at most 14-15 for durable high-ROIC compounders). `start_index` is the start you choose on "
              "the index above (a bear case may add its own `start_index`)."]  # fmt: skip
    return "\n".join(str(x) for x in lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("tickers", nargs="+")
    ap.add_argument("--set", default="benchmark", choices=["benchmark", "portfolio", "test", "custom"])
    ap.add_argument("--offline", action="store_true", help="Skip the live Yahoo check of splits, shares and reports.")
    ap.add_argument("--anonymous", action="store_true",
                    help="Write each ticker's anonymous numbers sheet to output/analyses/.work/anon/<code>.md and print "
                         "only the code and the path (the sheet is for an appraiser who must not know the company).")  # fmt: skip
    ap.add_argument(
        "--full",
        action="store_true",
        help="Print full Report_1 and Report_2 to stdout even when passes agreed (always saved to .work/<T>_dossier.md).",
    )
    ap.add_argument("--force", action="store_true",
                    help="Appraise a ticker screen.py --explain showed within 24 h (only on the user's explicit word).")  # fmt: skip
    a = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # report text carries non-cp1252 characters
    tickers = [t.strip().upper() for t in a.tickers]
    firewall.refuse(tickers, a.force)
    rows = load_rows(tickers, a.set)
    WORK.mkdir(parents=True, exist_ok=True)
    universe = load_universe()  # once for all tickers; the outside view is the benchmark's
    for t in tickers:
        hit = rows[rows["Ticker"] == t]
        if hit.empty:
            print(f"## {t}: not in data/ranked_{a.set}.parquet (check the ticker suffix, or the set)\n")
            continue
        if a.anonymous:
            code = anon_code(t)
            path = ANON / f"{code}.md"
            path.write_text(anonymous_sheet(hit.iloc[0], code, universe), encoding="utf-8")
            print(f"{t} -> {code}: {path}")
            continue
        live = None if a.offline else live_facts(t)
        full_text = dossier(hit.iloc[0], a.set, universe, live, compact=False)
        (WORK / f"{t}_dossier.md").write_text(full_text, encoding="utf-8")
        out_text = full_text if a.full else dossier(hit.iloc[0], a.set, universe, live, compact=True)
        print(out_text, "\n\n" + "=" * 80 + "\n")


if __name__ == "__main__":
    main()
