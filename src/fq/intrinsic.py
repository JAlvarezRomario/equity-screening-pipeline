"""The site's one yield hurdle and the record facts the `outperform-15y` skill's dossier reads. Pure: no network, no
model, no site.

Until Dec 13, 2026 this module also turned two AI value passes (`fq value`) into a value per share and a margin of
safety; those were removed (user's choice: the pipeline serves facts, grades and checks, and estimating a value is the
outperform-15y agent's work). `data/intrinsic.parquet` keeps the old answers, read by nothing. Nothing here enters
Value, Quality, a rank or a flag."""

from __future__ import annotations

import json
import math

import pandas as pd

from fq.metrics.common import _row_years
from fq.metrics.normalise import _normal_level, growth_profile
from fq.settings import GAINS_INSIDE_MODELS

# The one yield hurdle of the site (user's choice, Dec 4, 2026, replacing four bars): the 10-year Treasury, at least
# `HURDLE_FLOOR` (Greenblatt), plus the home country's sovereign spread. The lists named cheap, Boring businesses,
# Ascending ROIC and The List test their yield against it (`report.screens.hurdle`).
HURDLE_FLOOR = 6.0  # %, USD, nominal (user's choice)
SPLIT_JUMP = 0.25  # a share count this far from the stored one is a split or a change of basis
LENDERS = frozenset({"bank", "insurer"})
GOOD_MGMT = 3.5
SURPLUS_COUNTED = 0.5  # of a positive surplus, with management at least GOOD_MGMT; none below it (the skill's cushion)


def _num(v) -> float:
    out = pd.to_numeric(v, errors="coerce")
    return float(out) if pd.notna(out) else math.nan


def hurdle(treasury, spread):
    """The yield to beat, % (a number or a Series): the 10-year Treasury, at least `HURDLE_FLOOR` (a blank Treasury
    counts as the floor), plus the home country's sovereign spread (a blank or negative one counts as 0, the US)."""
    t = pd.to_numeric(treasury, errors="coerce")
    sp = pd.to_numeric(spread, errors="coerce")
    if isinstance(t, pd.Series) or isinstance(sp, pd.Series):
        t = t if isinstance(t, pd.Series) else pd.Series(t, index=sp.index, dtype=float)
        sp = sp if isinstance(sp, pd.Series) else pd.Series(sp, index=t.index, dtype=float)
        return t.astype(float).fillna(HURDLE_FLOOR).clip(lower=HURDLE_FLOOR) + sp.astype(float).fillna(0.0).clip(
            lower=0
        )
    t = HURDLE_FLOOR if pd.isna(t) else max(HURDLE_FLOOR, float(t))
    return t + (0.0 if pd.isna(sp) else max(0.0, float(sp)))


def newest_shares(row) -> float:
    """The newest statement share count (already on the quoted share's basis, `fetch._align_share_basis`), in
    millions. Never market cap over price."""
    for period in ("TTM", "Y0"):
        v = _num(row.get(f"Ordinary Shares Number_{period}"))
        if v > 0:
            return v / 1e6
    return math.nan


def facts(row, scale: float = 1.0) -> dict:
    """What a prepared row says, price-free: grades, the earnings check's topics and normal year, the cycle, net debt /
    EBIT (operating companies), the record's normal earnings (`cap`: millions, times `scale` for an exchange rate; Y0
    out where the TTM covers most of it, Dec 6, 2026) and the yield hurdle (`hurdle`). A missing grade counts as an
    ordinary one (3). Read by the outperform-15y dossier."""
    lender = row.get("Business_Model") in LENDERS
    moat, mgmt = _num(row.get("Grade_Moat")), _num(row.get("Grade_Mgmt"))
    concept = "Net_Income_Clean" if lender else "Owner_Earnings"
    # Y0 left out where the TTM shares most of its quarters (`_row_years`), so the latest year is not counted twice.
    # The record's normal level, as Value reads it (Dec 6, 2026, was the plain mean, which held a company rising every
    # year at its level of ~1.5 years ago): the latest for a steady climber, the median for a spike or a recovery, the
    # lower of median and mean for a cyclical or a model whose profit holds market gains (`normalise._pick_level`).
    profile = growth_profile(row, concept, _row_years(row, concept, ["Y3", "Y2", "Y1", "Y0", "TTM"], "Y0"))
    mid_cycle = row.get("Cyclical") == True or row.get("Business_Model") in GAINS_INSIDE_MODELS  # noqa: E712
    caps = [_normal_level(profile["vals"], profile["status"], mid_cycle) / 1e6 * scale] if profile["vals"] else []
    nd_ebit = _num(row.get("NetDebt_to_EBIT"))
    if lender or row.get("Financial_Mode") == True:  # noqa: E712  a lender's debt is its business
        nd_ebit = math.nan
    normal = _num(row.get("Check_Earnings_Normal_Owner_Earnings")) * scale
    if not lender and not math.isnan(normal):  # a lender's normal year there is after an inflation charge
        caps.append(normal)
    try:
        topics = {t["name"]: t["status"] for t in json.loads(row.get("Check_Earnings_Topics") or "[]")}
    except (TypeError, KeyError, ValueError):
        topics = {}
    return {"lender": lender, "moat": 3.0 if math.isnan(moat) else moat, "mgmt": 3.0 if math.isnan(mgmt) else mgmt,
            "hurdle": hurdle(row.get("Treasury_Yield"), row.get("Sovereign_Spread")),
            "cyclical": row.get("Cyclical") == True,  # noqa: E712
            "cycle": topics.get("Cycle"), "ai": topics.get("AI and robotics"), "net_debt_ebit": nd_ebit,
            "cap": min(caps) if caps else math.nan}  # fmt: skip
