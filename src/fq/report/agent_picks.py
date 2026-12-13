"""Agent's 15-year picks (user's design, Dec 13, 2026): the appraisals of the `outperform-15y` skill, an AI agent's,
as a list. The skill stores one verdict and one maximum buy price (USD a share) per company it appraised, in
`output/analyses/history.json`; this reads them and sets them against today's price. No model is called here, nothing
reaches a score or a rank, and a run without the file has an empty list. The site's floors on trading volume and record do
not apply to it (user's choice: every company that qualifies is shown).

The list: the `AGENT_N` companies nearest to qualifying. First those that qualify today (verdict OUTPERFORM
CANDIDATE and the price at or under the maximum buy price), the best odds first; then the closest, the lowest price
over maximum buy price first (WATCH: the business passes, the price does not; or a candidate whose price has since run
past its maximum). REJECT is never listed. The check of earnings shades nothing here: the appraisal estimates normal
earnings itself (user's choice).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

AGENT_LIST = "Agent's 15-year picks"
AGENT_N = 20
CANDIDATE, WATCH = "OUTPERFORM CANDIDATE", "WATCH"
# A price this many times above or below the price the appraisal saw is read as a split or a unit change, not a move:
# the stored maximum buy price no longer compares, so the company is shown unpriced and shaded.
UNIT_BREAK = 2.5


def history_path(output_dir: Path) -> Path:
    return output_dir / "analyses" / "history.json"


def load(path: Path) -> pd.DataFrame:
    """One row per appraised company, the skill's stored verdict; empty without the file."""
    try:
        rows = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return pd.DataFrame()
    out = pd.DataFrame([r for r in rows if isinstance(r, dict) and r.get("ticker")])
    return out if out.empty else out.drop_duplicates("ticker", keep="last").set_index("ticker")


def attach(df: pd.DataFrame, stored: pd.DataFrame) -> pd.DataFrame:
    """`df` with `Agent_Verdict`, `Agent_Price_to_Max` (today's price over the maximum buy price, both in USD),
    `Agent_Return` (the base case's yearly return at the price the appraisal saw), `Agent_Odds` (the chance of
    clearing the bar, shrunk, %) and `Agent_Date`."""
    if stored.empty:
        return df
    ticker = df["Ticker"]

    def column(name: str) -> pd.Series:
        return ticker.map(stored[name]) if name in stored.columns else pd.Series(np.nan, index=df.index)

    # `currentPrice` is already in US dollars, as every stored price is.
    now = pd.to_numeric(df["currentPrice"], errors="coerce") if "currentPrice" in df.columns else np.nan
    now = pd.Series(now, index=df.index, dtype=float)
    verdict = column("verdict")
    then = pd.to_numeric(column("price_usd"), errors="coerce")
    max_buy = pd.to_numeric(column("max_buy_price_usd"), errors="coerce")
    same_unit = ~((now > then * UNIT_BREAK) | (now < then / UNIT_BREAK))
    return df.assign(
        Agent_Verdict=verdict,
        Agent_Price_to_Max=(now / max_buy).where((max_buy > 0) & (now > 0) & same_unit),
        Agent_Return=pd.to_numeric(column("base_irr"), errors="coerce"),
        Agent_Odds=pd.to_numeric(column("p_edge_shrunk_pct"), errors="coerce"),
        Agent_Date=column("analysed_at"),
    )


def picks(df: pd.DataFrame, n: int) -> pd.DataFrame:
    """The list's rows, at most `AGENT_N`: `Agent_Order` (1 = first), `Agent_Pass`, and `Grade_Pass` True where graded
    (the appraisal weighs moat and management itself, so no grade shades a row)."""
    empty = df.iloc[0:0].assign(Agent_Order=None, Agent_Pass=None, Grade_Pass=None, Check_Pass=None)
    if "Agent_Verdict" not in df.columns:
        return empty
    out = df[df["Agent_Verdict"].isin((CANDIDATE, WATCH))]
    if out.empty:
        return empty
    ratio = out["Agent_Price_to_Max"]
    passes = (out["Agent_Verdict"] == CANDIDATE) & (ratio <= 1)
    order = pd.DataFrame(
        {"rest": ~passes, "key": ratio.where(~passes, -out["Agent_Odds"].fillna(0)), "ticker": out["Ticker"]}
    ).sort_values(["rest", "key", "ticker"], kind="stable", na_position="last")
    out = out.loc[order.index]
    graded = out.get("Grade_Moat", pd.Series(np.nan, index=out.index)).notna()
    return out.assign(
        Agent_Order=np.arange(1, len(out) + 1),
        Agent_Pass=pd.Series(passes.loc[out.index].tolist(), index=out.index, dtype=object),
        Grade_Pass=pd.Series([True if g else None for g in graded], index=out.index, dtype=object),
        Check_Pass=pd.Series(None, index=out.index, dtype=object),
    ).head(min(n, AGENT_N))
