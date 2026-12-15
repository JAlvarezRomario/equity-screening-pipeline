"""Like for like: the run's options against the index fund, every row on one basis (user, Dec 14, 2026).

    uv run python .claude/skills/portfolio-6y/scripts/compare.py output/analyses/portfolio/<date>_advice.json

Reads the advice JSON `advise.py` saved and prints one table. Every row is the same thing: the yearly return over the
next `horizon.YEARS` years on today's value of the whole portfolio, after the user's tax on dividends and gains
(the gains taxed as if all were sold in year 6) and after the trades' tax and fees paid today, in USD, P10 / P50 / P90
of one simulation on the run's shared factors (`horizon.Shocks(seed=0)`, as `advise.py` draws them). Rows:

- Keep as is: the portfolio untouched (cash earning `horizon.CASH_RATE_PCT` before tax).
- Option A, Option B, Option C (derisk): after the run's orders.
- Sell all, buy the index fund: every holding sold today (tax on its gain, a loss credited; the fee on the sale and on
  the buy), cash pays the buy fee only, all of it into the index fund. This is the one row that answers "would the
  index fund have done better with this money?", since the old gains are taxed in it as they would really be.
- Index fund, fresh money: new money with no old gains, before the 1% buy fee; compare it with the new-money figures
  of single names (the buy universe), never with the portfolio rows.

Each figure is also shown real (less `INFLATION_PCT`, the US inflation the appraisals assume) and as the 6-year total
of the P50. Not a forecast of prices: the appraisals' cases run through the 6-year engine.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import advise  # noqa: E402
import horizon  # noqa: E402

INFLATION_PCT = 2.7  # the US inflation the outperform-15y appraisals assume, % a year (Dec 2026)


def sell_all_investable(
    holdings: list[dict], cash: float, fee_pct: float, tax_pct: float, fixed: float = 0.0
) -> float:
    """Share of the traded portfolio (`100 - fixed`) left to invest in the index fund when every non-index holding is
    sold today: each pays tax on its gain (a loss credited) and the fee on both sides; cash pays the buy fee. An
    existing `INDEX` holding is not sold (handled separately on its own hold draws)."""
    base = 100.0 - float(fixed or 0.0)
    if base <= 0:
        return 0.0
    f = fee_pct / 100
    out = cash / base * (1 - f)
    for h in holdings:
        if h.get("ticker") == advise.INDEX:
            continue
        g = h["gain"] / 100
        out += h["weight"] / base * (1 - tax_pct / 100 * g / (1 + g) - f) * (1 - f)
    return out


def inflation_of(advice: dict) -> float:
    """Median `us_inflation_pct` from the advice's appraisals, falling back to `INFLATION_PCT`."""
    vals = [
        float(x["us_inflation_pct"])
        for x in (advice.get("holdings") or []) + (advice.get("universe") or [])
        if isinstance(x.get("us_inflation_pct"), (int, float))
    ]
    return float(np.median(vals)) if vals else INFLATION_PCT


def irr_from_wealth(wealth: np.ndarray, years: int = horizon.YEARS) -> np.ndarray:
    return (np.maximum(wealth, 0.0) ** (1 / years) - 1) * 100


def quantiles(x: np.ndarray) -> dict:
    return {k: float(np.percentile(x, p)) for k, p in (("p10", 10), ("p50", 50), ("p90", 90))}


def real(nominal_pct: float, inflation_pct: float = INFLATION_PCT) -> float:
    return ((1 + nominal_pct / 100) / (1 + inflation_pct / 100) - 1) * 100


def total(rate_pct: float, years: int = horizon.YEARS) -> float:
    return ((1 + rate_pct / 100) ** years - 1) * 100


def rows(advice: dict) -> dict[str, dict]:
    """The table's rows, P10/P50/P90 nominal % a year, from a saved advice record."""
    shocks = horizon.Shocks(horizon.SIM_N, seed=0)
    idx = np.asarray(advise.build_index(shocks)["draws_new"], dtype=float)
    fixed = float(advice.get("fixed") or 0.0)
    base = 100.0 - fixed
    inv = sell_all_investable(advice["holdings"], advice["cash"], advice["settings"]["trade_cost"], horizon.TAX_PCT, fixed)
    wealth = inv * (1 + idx / 100) ** horizon.YEARS
    for h in advice["holdings"]:
        if h.get("ticker") == advise.INDEX and base > 0:
            held_idx = np.asarray(advise.build_index(shocks, gain=h["gain"])["draws_hold"], dtype=float)
            wealth = wealth + (h["weight"] / base) * (1 + held_idx / 100) ** horizon.YEARS
    out = {
        "Keep as is": advice["results"]["full"]["before"],
        "Option A (full universe)": advice["results"]["full"]["after"],
        "Option B (add to holdings only)": advice["results"]["held"]["after"],
    }
    if "derisk" in advice["results"]:  # advice saved before Dec 14, 2026 has no option C
        out["Option C (derisk)"] = advice["results"]["derisk"]["after"]
    return out | {
        "Sell all, buy the index fund": quantiles(irr_from_wealth(wealth)),
        "Index fund, fresh money (compare with single names only)": quantiles(idx),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("advice")
    a = ap.parse_args()
    advice = json.loads(Path(a.advice).read_text(encoding="utf-8"))
    infl = inflation_of(advice)
    print(f"Yearly return over {horizon.YEARS} years on today's value, after tax and fees, USD; "
          f"real = less {infl:g}% US inflation. P10 = 1 in 10 worse, P50 = middle, P90 = 1 in 10 better.")  # fmt: skip
    print("| | P10 | P50 | P90 | P10 real | P50 real | P90 real | P50, 6-year total | P50 real, 6-year total |")
    print("|---|---|---|---|---|---|---|---|---|")
    for name, v in rows(advice).items():
        nom = [v[k] for k in ("p10", "p50", "p90")]
        cells = [f"{x:.1f}%" for x in nom + [real(x, infl) for x in nom]]
        cells += [f"{total(nom[1]):+.0f}%", f"{total(real(nom[1], infl)):+.0f}%"]
        print(f"| {name} | " + " | ".join(cells) + " |")


if __name__ == "__main__":
    main()
