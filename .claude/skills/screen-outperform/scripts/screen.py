"""Price-aware, blind-output candidate screener for `outperform-15y`.

    uv run python .claude/skills/screen-outperform/scripts/screen.py [--top 25] [--set benchmark]

Ranks the pipeline's universe by an explicit 15-year outperformance prior combining:
  1. Entry cheapness (equity-level `EPV_Per_Share_Yield` + haircut excess-cash cushion for operating
     companies; `Effective_NAV_to_Price` / `NAV_to_Price` for holdings/financials),
  2. Year-10 runway (`Revenue_Per_Share_CAGR`, `Per_Share_Compounding`, `Share_Reduction_Rate`, or
     `Book_Per_Share_Compounding`), gated by the return identity (yield + real growth, see RETURN_*), and
  3. Durability & forensic cleanliness (`Quality_Score`, `ROIC_Norm`, Moat/Management grades,
     clean Beneish/FCF/leverage, and penalties for `Peak_Margin` / `Cyclical`), and
  4. A soft owner-alignment bonus (`heldPercentInsiders` between 10% and 60%; operating firms only).

INFORMATION FIREWALL:
By default, stdout prints ONLY the shuffled list of selected tickers (one per line or space-separated
with `--line`), with zero prices, yields, multiples, Value scores, or ranks — so the output can be
handed straight to `outperform-15y` without breaking price-blindness.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

OUTPERFORM_SCRIPTS = Path(__file__).resolve().parents[2] / "outperform-15y" / "scripts"
if str(OUTPERFORM_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(OUTPERFORM_SCRIPTS))
import firewall  # noqa: E402  --explain records its tickers; dossier.py refuses them for 24 h
import reveal  # noqa: E402  country_spread (riskier of HQ and reporting economy x 1.5)

ROOT = Path(os.environ.get("FQ_SKILL_ROOT") or Path(__file__).resolve().parents[4])  # tests point it at a tmp dir
ANALYSES_DIR = ROOT / "output" / "analyses"
# Scored on NAV only: their earnings, capex and debt are not an operating company's. `client_cash` (payroll,
# clearing, payments) is an operating model per `fq/settings.py`. `asset_heavy` stays on the operating gates
# (ROIC, Beneish, FCF, leverage) and may be cheap on either yardstick (Dec 11, 2026).
NAV_MIN_GROWTH = 3.0  # normalization floor for `Book_Per_Share_Compounding` in the prior (the gate uses the return identity)
# The NAV arm was shut by a units bug until Dec 11, 2026; it was capped at 30% of the picks until NAV-lens appraisals
# existed. By Dec 15, 2026 there were 32: 3 OUTPERFORM CANDIDATEs (9%), as the growth route's 5 of 66 (8%). Raised to
# half, still a cap so one lens cannot fill a batch.
MAX_NAV_SHARE = 0.5
# The return identity (Dec 15, 2026; replaces the growth route, revenue/share >= 8%, and the cash-cow route, yield >=
# 12%, which left a 8-12% yield growing 3-8% in neither, though outperform-15y's Year-10 gate has tested durability,
# not growth, since Dec 11). Held at a steady multiple, a share returns its owner yield plus nominal growth: yield +
# real growth + about 3% US inflation, against a 10% base hurdle plus a point for the exit multiple's drift:
RETURN_MIN = 8.0  # EPV_Per_Share_Yield + real per-share growth (capped at RETURN_GROWTH_CAP), %
RETURN_GROWTH_CAP = 12.0  # past growth above this rarely lasts (outperform-15y/references/base-rates.md)
# Durability: the Year-10 gate wants the base case's earnings per share kept in real terms; a past real decline beyond
# measurement noise fails it.
MIN_REAL_GROWTH = -1.5
# Below this real growth the yield carries the return, so the earnings must be steady and not falling (the old cash
# cow's tests): lumpy earnings are the trap a flat business hides.
STEADY_BELOW_GROWTH = 3.0
STEADY_MIN_SMOOTHNESS = 0.45  # Owner_Smoothness
US_INFLATION_DEFAULT = 0.03  # when `Inflation_US_Mean` is missing
# Grades (Dec 15, 2026): the average of Moat and Management at least GRADE_MIN_AVG and neither below GRADE_MIN_EACH.
# One grade at 3.0 used to exclude: 0151.HK (Management 3.0) and 0900.HK (Moat 3.0) became OUTPERFORM CANDIDATEs.
GRADE_MIN_EACH, GRADE_MIN_AVG = 3.0, 3.25
# A failed earnings or book check costs prior points instead of excluding (3998.HK failed it and still became an
# OUTPERFORM CANDIDATE); the appraisal reads the check and judges it. `Data_Suspect` still excludes.
FAILED_CHECK_PENALTY = 0.08
# Owner alignment (Dec 12, 2026, from REFERENCES/Screening Long-Term Market Outperformers.pdf, Pillar 6): founder-led
# firms beat by about 4.4% a year after controls (Fahlenbrach 2009); family-controlled firms by about 3% a year, 5.4%
# among small caps (Credit Suisse Family 1000). A soft bonus, never a gate (the user's choice): 0 below 10% held by
# insiders, rising to the full bonus at 20%, held to 60%, and 0 above, where control (a wedge between votes and cash
# flows, related-party leakage, a thin float) matters more than alignment. Yahoo's figure counts any insider block,
# a parent's included, so the appraisal's business gate still says who the owner is. Operating firms only.
OWNER_MIN, OWNER_FULL, OWNER_MAX = 0.10, 0.20, 0.60
OWNER_BONUS = 0.05  # 5 prior points
NAV_MODELS = frozenset({"holding", "bank", "insurer", "float"})
DUAL_CHEAP_MODELS = frozenset({"asset_heavy"})

NEEDED_COLS = [
    "Ticker", "shortName", "country", "financialCurrency", "sector", "industry", "Business_Model",
    "Quality_Score", "Value_Score", "Rank",
    "EPV_Per_Share_Yield", "Owner_Yield", "Effective_NAV_to_Price", "NAV_to_Price",
    "Dividend_Yield", "Excess_Cash", "Effective_MarketCap",
    "ROIC_Norm", "ROIC_Trend", "Per_Share_Compounding", "Revenue_Per_Share_CAGR",
    "Owner_Earnings_Compounding", "Owner_Smoothness", "Owner_Trend",
    "Share_Reduction_Rate", "NAV_Compounding", "Book_Per_Share_Compounding",
    "Excess_Inflation_10Y", "Inflation_US_Mean", "Peak_Margin_Ratio",
    "Beneish_M", "FCF_Conversion", "NetDebt_to_EBIT",
    "Data_Suspect", "Accounting_Flag", "Cyclical", "Peak_Margin", "Distress",
    "heldPercentInsiders",
]


def _done_tickers() -> set[str]:
    """Tickers that already have a memo in output/analyses/ or an entry in history.json."""
    done: set[str] = set()
    if not ANALYSES_DIR.exists():
        return done
    hist = ANALYSES_DIR / "history.json"
    if hist.exists():
        import json

        try:
            for row in json.loads(hist.read_text(encoding="utf-8")):
                if isinstance(row, dict) and row.get("ticker"):
                    done.add(str(row["ticker"]))
        except (TypeError, ValueError):
            pass
    for p in ANALYSES_DIR.glob("*.md"):
        parts = p.stem.split("_", 1)
        if len(parts) == 2 and len(parts[0]) == 10 and parts[0][4] == "-":
            done.add(parts[1])
    return done


def _nav_ratio(df: pd.DataFrame) -> pd.Series:
    """NAV / price as a ratio (1.0 = priced at NAV). The parquet stores `Effective_NAV_to_Price` and `NAV_to_Price`
    in percent (median about 41); they were once read as ratios, which shut the NAV arm (fixed Dec 11, 2026)."""
    eff = pd.to_numeric(df.get("Effective_NAV_to_Price"), errors="coerce")
    raw = pd.to_numeric(df.get("NAV_to_Price"), errors="coerce")
    return eff.combine_first(raw) / 100.0


def _num(df: pd.DataFrame, col: str) -> pd.Series:
    """A column as floats; all NaN when absent."""
    if col not in df:
        return pd.Series(np.nan, index=df.index, dtype=float)
    return pd.to_numeric(df[col], errors="coerce")


def _real_growth(df: pd.DataFrame) -> pd.Series:
    """Real per-share growth, % a year: `Per_Share_Compounding` (revenue per share for operating firms, book per share
    for financials, in US terms, nominal, R²-shrunk; `metrics/valuation.py`), else `Revenue_Per_Share_CAGR` (US terms,
    nominal), less US inflation over the same years (`Inflation_US_Mean`, a fraction)."""
    nominal = _num(df, "Per_Share_Compounding").combine_first(_num(df, "Revenue_Per_Share_CAGR"))
    return nominal - _num(df, "Inflation_US_Mean").fillna(US_INFLATION_DEFAULT) * 100.0


def _country_group(c: str | None) -> str:
    """Group China, Hong Kong and Macau as one risk bucket (matching `history.py` and `portfolio-6y`)."""
    s = str(c or "Unknown")
    return "China / Hong Kong" if s in ("China", "Hong Kong", "Macau") else s


def _spread_and_country(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """(equity country spread %, riskier country) per row via `reveal.country_spread`, cached by (country, currency)."""
    hq = df["country"] if "country" in df else pd.Series(None, index=df.index)
    ccy = df["financialCurrency"] if "financialCurrency" in df else pd.Series(None, index=df.index)
    cache: dict[tuple, tuple[float, str | None]] = {}
    spreads, countries = [], []
    for c, f in zip(hq, ccy, strict=True):
        key = (c if isinstance(c, str) else None, f if isinstance(f, str) else None)
        if key not in cache:
            cache[key] = reveal.country_spread({"country": key[0], "financialCurrency": key[1]})
        sp, where = cache[key]
        spreads.append(sp)
        countries.append(where or key[0] or "Unknown")
    return pd.Series(spreads, index=df.index, dtype=float), pd.Series(countries, index=df.index, dtype=object)


def _steady(df: pd.DataFrame) -> pd.Series:
    """Smooth owner earnings (`Owner_Smoothness` >= STEADY_MIN_SMOOTHNESS) whose trend is not falling."""
    return ((_num(df, "Owner_Smoothness") >= STEADY_MIN_SMOOTHNESS) & (_num(df, "Owner_Trend") >= 0)).fillna(False)


def _return_ok(df: pd.DataFrame, epv: pd.Series, min_epv_yield: float, spread: pd.Series | float = 0.0) -> pd.Series:
    """The operating arm's runway gate (see RETURN_*): owner yield in [min_epv_yield, 45], real growth at least
    MIN_REAL_GROWTH, yield + real growth (capped) - country equity spread at least RETURN_MIN, and steady earnings
    where real growth is below STEADY_BELOW_GROWTH."""
    g = _real_growth(df)
    ok = (epv >= min_epv_yield) & (epv <= 45.0) & (g >= MIN_REAL_GROWTH)
    ok &= epv + g.clip(upper=RETURN_GROWTH_CAP) - spread >= RETURN_MIN
    ok &= (g >= STEADY_BELOW_GROWTH) | _steady(df)
    return ok.fillna(False)


def _grades_ok(moat: pd.Series, mgmt: pd.Series, graded_only: bool) -> pd.Series:
    """GRADE_MIN_EACH on each grade and GRADE_MIN_AVG on their average; ungraded passes unless `graded_only`."""
    graded = moat.notna() & mgmt.notna()
    ok = (moat >= GRADE_MIN_EACH) & (mgmt >= GRADE_MIN_EACH) & ((moat + mgmt) / 2.0 >= GRADE_MIN_AVG)
    if graded_only:
        return ok.fillna(False)
    return (~graded & (moat.isna() | (moat >= GRADE_MIN_EACH)) & (mgmt.isna() | (mgmt >= GRADE_MIN_EACH))) | ok


def _insiders(df: pd.DataFrame) -> pd.Series:
    """Share held by insiders as a fraction; NaN where Yahoo gives none or one above 100% (a glitch)."""
    if "heldPercentInsiders" not in df:
        return pd.Series(np.nan, index=df.index)
    held = pd.to_numeric(df["heldPercentInsiders"], errors="coerce")
    return held.where(held <= 1.0)


def _owner_bonus(df: pd.DataFrame) -> pd.Series:
    """Owner-alignment bonus in prior points / 100 (see OWNER_*): a ramp from OWNER_MIN to OWNER_FULL, flat to
    OWNER_MAX, 0 outside and where Yahoo gives no figure or one above 100% (a glitch)."""
    held = _insiders(df)
    ramp = ((held - OWNER_MIN) / (OWNER_FULL - OWNER_MIN)).clip(0.0, 1.0)
    return (ramp.where(held <= OWNER_MAX, 0.0) * OWNER_BONUS).fillna(0.0)


def _clip_norm(s: pd.Series, lo: float, hi: float) -> pd.Series:
    return ((pd.to_numeric(s, errors="coerce") - lo) / (hi - lo)).clip(0.0, 1.0)


def score_universe(
    set_name: str = "benchmark",
    *,
    min_quality: float = 65.0,
    min_epv_yield: float = 8.0,
    min_nav_to_price: float = 0.85,
    min_mcap_m: float = 50.0,
    min_roic: float = 10.0,
    min_rev_cagr: float = 8.0,
    min_nav_growth: float = NAV_MIN_GROWTH,
    graded_only: bool = False,
    exclude_done: bool = True,
    max_per_country: int = 5,
    max_per_industry: int = 3,
    max_nav_share: float = MAX_NAV_SHARE,
    top: int | None = 25,
) -> pd.DataFrame:
    """The picks, best prior first (all that pass when `top` is None), after the diversification caps."""
    path = ROOT / "data" / f"ranked_{set_name}.parquet"
    if not path.exists():
        sys.exit(f"{path} not found.")

    have = set(pq.read_schema(path).names)
    df = pd.read_parquet(path, columns=[c for c in NEEDED_COLS if c in have])

    # Attach latest qualitative grades and checks if present
    grades_path = ROOT / "data" / "grades.parquet"
    if grades_path.exists():
        g = pd.read_parquet(grades_path).drop_duplicates("Ticker", keep="last")
        g_cols = [c for c in ("Ticker", "Moat", "Management") if c in g.columns]
        df = df.merge(g[g_cols], on="Ticker", how="left")
    else:
        df["Moat"] = np.nan
        df["Management"] = np.nan

    checks_path = ROOT / "data" / "checks.parquet"
    if checks_path.exists():
        c = pd.read_parquet(checks_path)
        ec = c[c["Kind"] == "earnings"].drop_duplicates("Ticker", keep="last")[["Ticker", "Pass"]].rename(
            columns={"Pass": "Earn_Pass"}
        )
        bc = c[c["Kind"] == "book"].drop_duplicates("Ticker", keep="last")[["Ticker", "Pass"]].rename(
            columns={"Pass": "Book_Pass"}
        )
        df = df.merge(ec, on="Ticker", how="left").merge(bc, on="Ticker", how="left")
    else:
        df["Earn_Pass"] = np.nan
        df["Book_Pass"] = np.nan

    if exclude_done:
        df = df[~df["Ticker"].isin(_done_tickers())]

    # Identify NAV-lens vs earnings-lens rows
    is_nav = df["Business_Model"].isin(NAV_MODELS) if "Business_Model" in df else pd.Series(False, index=df.index)

    # Hard forensic & data-hygiene filters
    ok = pd.Series(True, index=df.index)
    if "Data_Suspect" in df:
        ok &= df["Data_Suspect"] != True  # noqa: E712
    if "Distress" in df:
        ok &= df["Distress"] != True  # noqa: E712
    if "Effective_MarketCap" in df and min_mcap_m > 0:
        ok &= pd.to_numeric(df["Effective_MarketCap"], errors="coerce").fillna(0) >= min_mcap_m * 1e6

    # Country equity risk spread (1.5x default spread of riskier of HQ and reporting economy)
    country_spread, spread_country = _spread_and_country(df)
    df["Country_Spread"] = country_spread
    df["Spread_Country"] = spread_country

    # Operating-company forensic, quality & Year-10 runway gates
    rev_cagr_raw = pd.to_numeric(df.get("Revenue_Per_Share_CAGR"), errors="coerce")
    psc_raw = pd.to_numeric(df.get("Per_Share_Compounding"), errors="coerce")
    roic_raw = pd.to_numeric(df.get("ROIC_Norm"), errors="coerce")
    acct_ok = (df["Accounting_Flag"] != True) if "Accounting_Flag" in df else pd.Series(True, index=df.index)  # noqa: E712
    nav_ratio = _nav_ratio(df)
    epv = pd.to_numeric(df.get("EPV_Per_Share_Yield"), errors="coerce")
    dual = df["Business_Model"].isin(DUAL_CHEAP_MODELS) if "Business_Model" in df else pd.Series(False, index=df.index)
    # `asset_heavy` may instead be cheap on NAV, then with the growth a NAV needs: revenue per share at least
    # min_rev_cagr or owner earnings per share at least 2 points more (both US terms, nominal).
    nav_growth_route = (rev_cagr_raw >= min_rev_cagr) | (psc_raw >= min_rev_cagr + 2.0)
    dual_nav = dual & (nav_ratio >= min_nav_to_price) & (nav_ratio <= 3.5) & nav_growth_route
    op_ok = (
        (pd.to_numeric(df["Quality_Score"], errors="coerce") >= min_quality)
        & (roic_raw >= min_roic)
        & (_return_ok(df, epv, min_epv_yield, country_spread) | dual_nav)
        & acct_ok
        & (pd.to_numeric(df.get("Beneish_M"), errors="coerce").isna() | (pd.to_numeric(df.get("Beneish_M"), errors="coerce") <= -1.78))
        & (pd.to_numeric(df.get("FCF_Conversion"), errors="coerce").fillna(0) >= 0.65)
        & (pd.to_numeric(df.get("NetDebt_to_EBIT"), errors="coerce").isna() | (pd.to_numeric(df.get("NetDebt_to_EBIT"), errors="coerce") <= 4.0))
    )

    # NAV-lens gates (nav_ratio is a ratio: 1.0 = priced at NAV): durability + return identity (matching operating arm)
    real_book_g = _num(df, "Book_Per_Share_Compounding") - _num(df, "Inflation_US_Mean").fillna(US_INFLATION_DEFAULT) * 100.0
    div_y_all = _num(df, "Dividend_Yield").fillna(0.0)
    nav_return_ok = (real_book_g >= MIN_REAL_GROWTH) & (
        div_y_all + real_book_g.clip(upper=RETURN_GROWTH_CAP) - country_spread >= RETURN_MIN
    )
    nav_ok = (
        (pd.to_numeric(df["Quality_Score"], errors="coerce").fillna(50) >= max(45.0, min_quality - 15.0))
        & (nav_ratio >= min_nav_to_price)
        & (nav_ratio <= 3.5)
        & nav_return_ok.fillna(False)
    )

    ok &= np.where(is_nav, nav_ok, op_ok)

    ok &= _grades_ok(pd.to_numeric(df["Moat"], errors="coerce"), pd.to_numeric(df["Management"], errors="coerce"),
                     graded_only)  # fmt: skip

    cand = df[ok].copy()
    if cand.empty:
        return cand

    is_nav_c = cand["Business_Model"].isin(NAV_MODELS) if "Business_Model" in cand else pd.Series(False, index=cand.index)

    # 1. Cheapness score (0..1, weight 0.40) — calibrated to the Dec 10 bar: bear floor 5.96%, base 10.96% (today 4% / 10% + spread)
    epv_y = pd.to_numeric(cand.get("EPV_Per_Share_Yield"), errors="coerce").fillna(0.0)
    # Sweet spot: 8% -> 0.0, 18%+ -> 1.0 (HACK.ST 9.1%, 3306.HK 10.7%, 2161.HK 15.3%)
    epv_score = _clip_norm(epv_y, 8.0, 18.0)

    # Healthy net-cash cushion (5%-25% of mcap) is positive; >35% signals idle cash hoarding / stagnant reinvestment
    mcap = pd.to_numeric(cand.get("Effective_MarketCap"), errors="coerce").replace(0, np.nan)
    cash_pct = (pd.to_numeric(cand.get("Excess_Cash"), errors="coerce").fillna(0.0) / mcap).clip(0.0, 0.8)
    cash_bonus = _clip_norm(cash_pct.clip(upper=0.25), 0.0, 0.20)

    val_score = _clip_norm(cand.get("Value_Score"), 60.0, 98.0).fillna(0.5)
    op_cheap = 0.70 * epv_score + 0.20 * val_score + 0.10 * cash_bonus

    nav_r_c = _nav_ratio(cand).fillna(0.0)
    nav_cheap = 0.75 * _clip_norm(nav_r_c, 0.85, 1.60) + 0.25 * val_score
    dual_c = cand["Business_Model"].isin(DUAL_CHEAP_MODELS) if "Business_Model" in cand else pd.Series(False, index=cand.index)
    cheap_score = np.where(is_nav_c, nav_cheap, np.where(dual_c, np.maximum(op_cheap, nav_cheap), op_cheap))

    # 2. Year-10 real compounding, fundable growth & earnings durability (0..1, weight 0.38)
    # Calibrated on 73 analyses: year10 passers had higher Rev CAGR, PSC, Owner_Smoothness (0.60 vs 0.45),
    # Owner_Trend (+0.91 vs 0.00), ROIC_Trend (+3.37 vs +0.93), and Fundable_G (13.5% vs 11.7%)
    rev_cagr = _clip_norm(cand.get("Revenue_Per_Share_CAGR"), 8.0, 26.0).fillna(0.2)
    psc = _clip_norm(cand.get("Per_Share_Compounding"), 8.0, 25.0).fillna(0.2)
    buyback = _clip_norm(cand.get("Share_Reduction_Rate"), 0.0, 5.0).fillna(0.0)
    div_y = pd.to_numeric(cand.get("Dividend_Yield"), errors="coerce").fillna(0.0)
    payout_proxy = (div_y / epv_y.replace(0, np.nan)).clip(0.0, 1.0).fillna(0.3)
    roic_cap = pd.to_numeric(cand.get("ROIC_Norm"), errors="coerce").clip(0.0, 60.0).fillna(12.0)
    fundable_g = (1.0 - payout_proxy) * roic_cap + pd.to_numeric(cand.get("Share_Reduction_Rate"), errors="coerce").clip(0.0, 6.0).fillna(0.0)
    fundable_s = _clip_norm(fundable_g, 6.0, 22.0).fillna(0.2)
    smooth_s = _clip_norm(cand.get("Owner_Smoothness"), 0.30, 0.85).fillna(0.4)
    trend_s = _clip_norm(cand.get("Owner_Trend"), -0.20, 1.50).fillna(0.4)
    op_growth = 0.25 * rev_cagr + 0.25 * psc + 0.20 * fundable_s + 0.15 * smooth_s + 0.10 * trend_s + 0.05 * buyback

    # Ex-dividend book growth per share, the figure the Year-10 gate tests (NAV_Compounding adds dividends back)
    nav_g = pd.to_numeric(cand.get("Book_Per_Share_Compounding"), errors="coerce")
    nav_growth = _clip_norm(nav_g, min_nav_growth, 16.0).fillna(0.3)
    # Steady names (real growth below STEADY_BELOW_GROWTH: the yield carries the return) are judged on steadiness, not
    # growth, and weigh cheapness more
    is_cow = ((~is_nav_c) & ~(_real_growth(cand) >= STEADY_BELOW_GROWTH)).to_numpy()
    cow_growth = 0.45 * smooth_s + 0.30 * trend_s + 0.25 * buyback
    growth_score = np.where(is_nav_c, nav_growth, np.where(is_cow, cow_growth, op_growth))

    # 3. Quality, moat, trend & vetting durability score (0..1, weight 0.22)
    q_s = _clip_norm(cand.get("Quality_Score"), 65.0, 95.0).fillna(0.4)
    roic_s = _clip_norm(cand.get("ROIC_Norm"), 12.0, 40.0).fillna(0.3)
    roic_trend_s = _clip_norm(cand.get("ROIC_Trend"), -1.0, 5.0).fillna(0.4)
    grade_avg = (pd.to_numeric(cand["Moat"], errors="coerce") + pd.to_numeric(cand["Management"], errors="coerce")) / 2.0
    grade_s = _clip_norm(grade_avg, 3.0, 4.5).fillna(0.35)  # ungraded carries higher qualitative-trap risk (Batch 3)
    qual_score = np.clip(0.35 * q_s + 0.25 * roic_s + 0.15 * roic_trend_s + 0.25 * grade_s, 0.0, 1.0)

    # Vetting bonuses (Batch 3: ungraded firms had ~70% qualitative reject rate vs ~25-30% for vetted firms)
    vet_bonus = np.zeros(len(cand), dtype=float)
    vet_bonus += np.where(grade_avg >= 3.5, 0.06, 0.0)
    vet_bonus += np.where((cand["Earn_Pass"] == True) | (cand["Book_Pass"] == True), 0.04, 0.0)  # noqa: E712

    # Penalties: peak margins, cyclicality, extreme idle cash hoarding (>35%), high-inflation FX drag (>5%), and a
    # failed earnings check (operating) or book check (NAV lens)
    penalty = np.zeros(len(cand), dtype=float)
    failed = np.where(is_nav_c, cand["Book_Pass"] == False, cand["Earn_Pass"] == False)  # noqa: E712
    penalty += np.where(failed, FAILED_CHECK_PENALTY, 0.0)
    if "Peak_Margin" in cand:
        penalty += np.where(cand["Peak_Margin"] == True, 0.06, 0.0)  # noqa: E712
    if "Cyclical" in cand:
        penalty += np.where(cand["Cyclical"] == True, 0.05, 0.0)  # noqa: E712
    penalty += np.where((~is_nav_c) & (cash_pct > 0.35), 0.06, 0.0)
    if "Excess_Inflation_10Y" in cand:
        exc_inf = pd.to_numeric(cand["Excess_Inflation_10Y"], errors="coerce").fillna(0.0)
        penalty += np.where(exc_inf > 0.05, 0.06, 0.0)
    # Country equity spread raises outperform-15y's bar directly: penalize prior modestly (1.5 pts per 1% spread, cap 8)
    penalty += (cand["Country_Spread"].fillna(0.0) * 0.015).clip(0.0, 0.08).to_numpy()

    # Operating firms only: a bank's or insurer's insider block is mostly a state, a parent or a foundation (China
    # Construction Bank's 58% is Central Huijin), which is control, not the founder or family the evidence measures.
    owner = np.where(is_nav_c, 0.0, _owner_bonus(cand).to_numpy())

    w_cheap, w_growth = np.where(is_cow, 0.55, 0.40), np.where(is_cow, 0.23, 0.38)
    cand["Prior_Score"] = (
        w_cheap * cheap_score + w_growth * growth_score + 0.22 * qual_score + vet_bonus + owner - penalty
    ) * 100.0
    cand["Insiders_Pct"] = (_insiders(cand) * 100.0).round(1)
    cand["Route"] = np.where(is_nav_c, "nav", np.where(is_cow, "steady", "growth"))
    cand["Lens_Hint"] = np.where(is_nav_c, "nav", "earnings")
    cand["Cash_Pct"] = (cash_pct * 100.0).round(1)
    cand = cand.sort_values("Prior_Score", ascending=False)

    # Apply diversification caps
    picked = []
    country_counts: dict[str, int] = {}
    industry_counts: dict[str, int] = {}
    if top is None:
        top = len(cand)
    nav_cap = math.floor(top * max_nav_share) if max_nav_share < 1 else top
    nav_picked = 0
    for _, row in cand.iterrows():
        ctry = _country_group(row.get("Spread_Country") or row.get("country"))
        ind = str(row.get("industry") or "Unknown")
        if max_per_country > 0 and country_counts.get(ctry, 0) >= max_per_country:
            continue
        if max_per_industry > 0 and industry_counts.get(ind, 0) >= max_per_industry:
            continue
        if row["Lens_Hint"] == "nav":
            if nav_picked >= nav_cap:
                continue
            nav_picked += 1
        picked.append(row)
        country_counts[ctry] = country_counts.get(ctry, 0) + 1
        industry_counts[ind] = industry_counts.get(ind, 0) + 1
        if len(picked) >= top:
            break

    return pd.DataFrame(picked)


def calibrate(set_name: str = "benchmark", **gates) -> str:
    """HUMAN REVIEW ONLY: how the prior ranks the tickers already appraised (`output/analyses/history.json`), on
    today's data with no caps. Aggregates only, no ticker beside a score. The appraisals' verdicts are the yardstick,
    not price returns: this checks that the screen agrees with `outperform-15y`."""
    import json

    hist_path = ANALYSES_DIR / "history.json"
    if not hist_path.exists():
        return f"{hist_path} not found."
    hist = pd.DataFrame(json.loads(hist_path.read_text(encoding="utf-8")))
    if "set" in hist:
        hist = hist[hist["set"].fillna(set_name) == set_name]
    res = score_universe(set_name, exclude_done=False, max_per_country=0, max_per_industry=0, max_nav_share=1.0,
                         top=None, **gates)  # fmt: skip
    cols = ["Ticker", "Prior_Score", "Route"]
    m = hist.merge(res[cols] if not res.empty else pd.DataFrame(columns=cols), left_on="ticker", right_on="Ticker",
                   how="left")  # fmt: skip
    m["passes"] = m["Prior_Score"].notna()
    out = [f"Screen pool today: {len(res)}; appraised: {len(m)}; appraised and passing: {int(m['passes'].sum())}; "
           f"left to appraise: {len(res) - int(m['passes'].sum())}", ""]  # fmt: skip
    out += ["Verdict by screen pass:", pd.crosstab(m["verdict"], m["passes"]).to_string(), ""]
    p = m[m["passes"]].copy()
    if len(p) >= 8:
        p["Quartile"] = pd.qcut(p["Prior_Score"].rank(method="first"), 4, labels=["Q1 low", "Q2", "Q3", "Q4 high"])
        out += ["Verdict by prior quartile (passing names):", pd.crosstab(p["Quartile"], p["verdict"]).to_string(), ""]
        med = [c for c in ("diff_vs_sp", "p_edge_shrunk_pct", "price_to_max") if c in p]
        out += ["Medians by quartile:", p.groupby("Quartile", observed=True)[med].median().round(2).to_string(), ""]
        out += ["Verdict by route:", pd.crosstab(p["Route"], p["verdict"]).to_string(), ""]
        for c in med[:2]:
            rho = p[["Prior_Score", c]].apply(pd.to_numeric, errors="coerce").corr("spearman").iloc[0, 1]
            out.append(f"Spearman prior vs {c}: {rho:.3f}")
    return "\n".join(out)


def main() -> None:
    ap = argparse.ArgumentParser(description="Price-aware, blind-output screener for outperform-15y.")
    ap.add_argument("--set", default="benchmark", help="Pipeline dataset (benchmark, portfolio, test)")
    ap.add_argument("--top", type=int, default=25, help="Number of tickers to select (default 25)")
    ap.add_argument("--min-quality", type=float, default=65.0, help="Minimum Quality_Score for operating firms")
    ap.add_argument("--min-epv-yield", type=float, default=8.0, help="Minimum EPV_Per_Share_Yield %% (default 8.0)")
    ap.add_argument("--min-nav-to-price", type=float, default=0.85, help="Minimum NAV/Price for NAV-lens firms")
    ap.add_argument("--min-mcap", type=float, default=50.0, help="Minimum market cap in $m (default 50)")
    ap.add_argument("--graded-only", action="store_true", help="Require Moat & Management grades >= 3.25")
    ap.add_argument("--include-done", action="store_true", help="Do not exclude tickers already in output/analyses/")
    ap.add_argument("--max-per-country", type=int, default=5, help="Max tickers per country (0 = unlimited)")
    ap.add_argument("--max-nav-share", type=float, default=MAX_NAV_SHARE,
                    help="Most of the picks that may be NAV-lens (banks, insurers, holdings; default 0.5, 1 = no cap)")
    ap.add_argument("--max-per-industry", type=int, default=3, help="Max tickers per industry (0 = unlimited)")
    ap.add_argument("--seed", type=int, default=None, help="Random seed for shuffling blind ticker output")
    ap.add_argument("--line", action="store_true", help="Print blind tickers space-separated on one line")
    ap.add_argument("--explain", action="store_true", help="HUMAN REVIEW ONLY: print scoring table (DO NOT pass to outperform-15y)")
    ap.add_argument("--calibrate", action="store_true",
                    help="HUMAN REVIEW ONLY: how the prior ranks the tickers already appraised (aggregates only)")
    args = ap.parse_args()

    if args.calibrate:
        print(calibrate(args.set, min_quality=args.min_quality, min_epv_yield=args.min_epv_yield,
                        min_nav_to_price=args.min_nav_to_price, min_mcap_m=args.min_mcap,
                        graded_only=args.graded_only))  # fmt: skip
        return

    res = score_universe(
        args.set,
        min_quality=args.min_quality,
        min_epv_yield=args.min_epv_yield,
        min_nav_to_price=args.min_nav_to_price,
        min_mcap_m=args.min_mcap,
        graded_only=args.graded_only,
        exclude_done=not args.include_done,
        max_per_country=args.max_per_country,
        max_per_industry=args.max_per_industry,
        max_nav_share=args.max_nav_share,
        top=args.top,
    )

    if res.empty:
        sys.exit("No candidates matched the filters.")

    if args.explain:
        firewall.record(res["Ticker"])
        print("WARNING: --explain exposes valuation metrics. Do NOT pass this output into a price-blind outperform-15y appraisal.\n")
        cols = [
            c for c in [
                "Ticker", "shortName", "country", "Lens_Hint", "Route", "Prior_Score",
                "Quality_Score", "Value_Score", "EPV_Per_Share_Yield", "Cash_Pct",
                "ROIC_Norm", "Revenue_Per_Share_CAGR", "Per_Share_Compounding",
                "Share_Reduction_Rate", "Insiders_Pct", "Moat", "Management", "Earn_Pass",
            ] if c in res.columns
        ]
        pd.set_option("display.max_columns", 20)
        pd.set_option("display.width", 240)
        print(res[cols].to_string(index=False, float_format=lambda x: f"{x:.1f}" if not math.isnan(x) else "n/a"))
        return

    # Strict blind output: shuffled ticker symbols ONLY
    tickers = res["Ticker"].tolist()
    rng = random.Random(args.seed)
    rng.shuffle(tickers)
    if args.line:
        print(" ".join(tickers))
    else:
        for t in tickers:
            print(t)


if __name__ == "__main__":
    main()
