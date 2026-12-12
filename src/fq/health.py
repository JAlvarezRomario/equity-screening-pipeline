"""Guards against stale caches and silent Yahoo schema changes."""

import logging

import pandas as pd

from fq import fx
from fq import settings as S
from fq.universe import financial_currency_overrides

log = logging.getLogger(__name__)


class CacheError(RuntimeError):
    """The cached data cannot be used as is; the message says what to do."""


def check_schema(df: pd.DataFrame) -> None:
    """Refuse a cache written by another schema version (e.g. before relative periods)."""
    found = df["Schema_Version"].dropna().unique().tolist() if "Schema_Version" in df.columns else []
    if found != [S.SCHEMA_VERSION]:
        raise CacheError(
            f"Cached data has schema {found or 'none'}, this version needs {S.SCHEMA_VERSION}. "
            "Delete it (`fq clean --cache`) and fetch again."
        )


def cache_age_days(df: pd.DataFrame) -> int | None:
    """Age of the oldest row in the cache."""
    if "Fetched_At" not in df.columns:
        return None
    stamps = pd.to_datetime(df["Fetched_At"], errors="coerce").dropna()
    return None if stamps.empty else (pd.Timestamp.now() - stamps.min()).days


def coverage(df: pd.DataFrame, cfg: S.Settings) -> dict[str, float]:
    """Share of companies with each critical concept in their newest period (TTM or latest annual)."""
    out = {}
    for concept in S.CRITICAL_CONCEPTS:
        cols = [f"{concept}_{p}" for p in ("TTM", cfg.latest) if f"{concept}_{p}" in df.columns]
        out[concept] = float(df[cols].notna().any(axis=1).mean()) if cols and len(df) else 0.0
    return out


def report(df: pd.DataFrame, cfg: S.Settings) -> list[str]:
    """Log data-health warnings and return them (empty list = healthy)."""
    warnings = []
    age = cache_age_days(df)
    if age is not None and age > cfg.max_cache_age_days:
        warnings.append(f"Cache is {age} days old (limit {cfg.max_cache_age_days}); consider `fq fetch`.")
    for concept, share in coverage(df, cfg).items():
        if len(df) >= 5 and share < S.CRITICAL_MIN_COVERAGE:
            warnings.append(
                f"Only {share:.0%} of companies have '{concept}': Yahoo may have renamed or dropped it "
                "(add the new name to settings.ALIASES)."
            )
    if "Stale_Annual" in df.columns:
        stale = df.loc[df["Stale_Annual"].astype(bool), "Ticker"].tolist()
        if stale:
            warnings.append(f"Latest annual report is over 15 months old for: {', '.join(stale)}.")
    if "FX_Source" in df.columns:
        stale = sorted({s for s in df["FX_Source"].dropna() if "stale" in s})
        if stale:
            warnings.append(f"Exchange rates were not live when fetching: {', '.join(stale)}.")
    if "financialCurrency" in df.columns:
        missing = df.loc[df["financialCurrency"].isna(), "Ticker"].tolist()
        if missing:
            warnings.append(
                f"No reporting currency stored for {len(missing)} companies (the quote's is used until their next "
                f"full fetch): {', '.join(missing[:20])}{' ...' if len(missing) > 20 else ''}."
            )
    suspects = currency_suspects(df)
    if suspects:
        warnings.append(
            f"Statements that look like US dollars tagged with another currency ({len(suspects)}; confirm each from "
            "its annual report and record it in lists/financial_currency.txt, the currency it reports in or, if "
            f"Yahoo is right, Yahoo's): {', '.join(suspects[:20])}{' ...' if len(suspects) > 20 else ''}."
        )
    for message in warnings:
        log.warning(message)
    return warnings


def currency_suspects(df: pd.DataFrame) -> list[str]:
    """Tickers whose statements look like dollars under another currency (`fx.statement_currency_suspect`) and
    are not yet in `lists/financial_currency.txt`."""
    need = {"Ticker", "Net Income_TTM", "marketCap", "trailingPE", "Fin_Rate"}
    if not need <= set(df.columns):
        return []
    checked = financial_currency_overrides()
    flags = [
        fx.statement_currency_suspect(ni, cap, pe, rate)
        for ni, cap, pe, rate in zip(
            df["Net Income_TTM"], df["marketCap"], df["trailingPE"], df["Fin_Rate"], strict=True
        )
    ]
    return [t for t, f in zip(df["Ticker"], flags, strict=True) if f and str(t).upper() not in checked]


# Dec 4, 2026: `Gross_Margin_Held` needs a cost shock (US inflation >= 4%) in the window or remembered
# (`fetch.remember_shock_margin`); blank, the list tests that read it pass everyone.
PRICING_POWER_MIN_COVERAGE = 0.8


def pricing_power_coverage(metrics: pd.DataFrame) -> float | None:
    """Of the companies with a gross margin series (3 or more, `Gross_Margin_StdDev`, not financial), the share with a
    `Gross_Margin_Held`; None when none has a series."""
    if "Gross_Margin_Held" not in metrics.columns or "Gross_Margin_StdDev" not in metrics.columns:
        return None
    base = metrics["Gross_Margin_StdDev"].notna()
    return float(metrics.loc[base, "Gross_Margin_Held"].notna().mean()) if base.any() else None


def warn_pricing_power(metrics: pd.DataFrame) -> None:
    """Log a warning when `pricing_power_coverage` falls under `PRICING_POWER_MIN_COVERAGE`."""
    share = pricing_power_coverage(metrics)
    if share is not None and share < PRICING_POWER_MIN_COVERAGE:
        log.warning("Gross margin through inflation known for only %.0f%% of companies with margins: the lists' "
                    "pricing-power test passes the rest untested (docs/method-notes.md)", share * 100)  # fmt: skip
