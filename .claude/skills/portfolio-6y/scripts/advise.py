"""portfolio-6y: trades that raise the portfolio's 6-year after-tax return, by the playbook's rules.

    uv run python .claude/skills/portfolio-6y/scripts/advise.py <input.csv> [--offline] [--live-top 25]
        [--stale T ...] [--no-ledger]

`<input.csv>` has the columns `name,ticker,weight_pct,gain_pct` (one row `CASH`). Tickers are the user's own symbols;
they are resolved to the pipeline's (`output/analyses/portfolio/tickers.json`, gitignored, editable by hand) and the
run stops on any it cannot resolve. Each holding is read from its locked outperform-15y appraisal and reveal
(`output/analyses/.work/<T>_appraisal.json`, `<T>_reveal.json`), priced live (`reveal.live_price_usd`, or the
reveal's price with `--offline`) and run through `horizon.py` (6 years, the investor's tax from `settings.local.json`).

Rules, in order (`references/playbook.md` gives their sources):
1. Thesis impaired (the appraisal's forensic or business gate failed) -> sell all, whatever the tax.
2. Stale (appraisal older than `STALE_DAYS`, or named with `--stale`) -> no trade; re-appraise first.
3. Weight above `MAX_WEIGHT` -> trim to it.
4. Weight below `MIN_WEIGHT` -> flagged; added to only as one of the best buys (rules 5 and 6).
5. Cash and proceeds -> the best 6-year after-tax P50 among holdings and the buy universe (outperform-15y OUTPERFORM
   CANDIDATE and WATCH names), each up to `MAX_WEIGHT`, a new name at least `MIN_WEIGHT`: always fully invested.
   At most `MAX_BUYS` names; among those within `TIE_BAND_PTS` of the best (closer than the appraisals can tell
   apart) the better P10 goes first.
6. Switch: a holding is sold when the place its money would go returns at least `SWITCH_BAR_PTS` a year more after
   the tax and trading cost paid today (P50), its bear (P10) is no worse, with no multiple moving it still gains
   `FLAT_BAR_PTS`, and the portfolio's own simulated P10 is no worse after it (names drawn together on shared
   factors, `horizon.Shocks`: a switch that concentrates the risk is refused).
7. Forced sale (user, Dec 15, 2026: every review sells `MAX_SELLS` whole holdings): while the sale limit allows, the
   holding whose switch has the best net edge is sold in full even below the bar: the after-tax P50 of where its
   money goes less its hold P50, the tax on its old gain and both fees counted (option C: the largest rise, or the
   smallest fall, of the portfolio's simulated P10). Stale holdings and the index fund are never forced.
The index fund (Dec 14, 2026): option A always holds `INDEX` among the buyable names (`horizon.index_view`: the
15-year skill's index, taxed as a fund), with no size, sector or country limit. A single name, held or new, takes new
money only when its new-money P50 beats the index fund's by `INDEX_MARGIN_PTS`; otherwise the money goes to the fund,
and a holding may be switched into it under rule 6. A WATCH name is one the 15-year skill says does not beat the index
by its bar at today's price, so the fund is the default it must beat. A holding of an index fund is mapped to `INDEX`
in `tickers.json`.
At most `MAX_SELLS` sales and `MAX_BUYS` buys per review. A buy never takes a sector or country above its cap;
holdings already above are reported, not sold. Three options are run: A on the full universe, B adding only to
existing positions, C "derisk" (user, Dec 14, 2026): the same outperform candidates, without the index fund, chosen
to raise the portfolio's own simulated P10 most with its P50 never lower (`decide(objective="derisk")`). Net buys below
`MIN_TRADE_PCT` are folded into the largest buy. `robustness()` reruns the rules of A and B on noisy figures (report
only). `derisk_table()` shows what `MIN_WEIGHT` of new money in each name does to the portfolio's P10 and P50.

Writes `output/analyses/portfolio/<date>_advice.json` and appends the run to `ledger.jsonl` beside it (never edited);
with `--tag NAME` (another person's portfolio), `<date>_NAME_advice.json`, `ledger_NAME.jsonl` and `tickers_NAME.json`.
`--fixed SYM ...`: input rows held but never traded nor appraised (a coin): they stay in the whole portfolio's
weights, size limits and sector and country caps; the return figures are the traded part's.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import functools
import json
import math
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import horizon  # noqa: E402

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "output" / "analyses" / ".work"
HISTORY = ROOT / "output" / "analyses" / "history.csv"
OUT = ROOT / "output" / "analyses" / "portfolio"
TICKERS = OUT / "tickers.json"
PIPELINE_PARQUETS = [ROOT / "data" / f"ranked_{s}.parquet" for s in ("benchmark", "portfolio")]
PIPELINE_CSVS = [ROOT / "output" / s / "full_analysis.csv" for s in ("benchmark", "portfolio")]

SWITCH_BAR_PTS = 3.0  # after-tax P50 points a year a switch must add (user, Dec 13, 2026)
MAX_WEIGHT = 20.0  # % of the portfolio: trim above, and a buy's limit (user, Dec 15, 2026; was 12)
MIN_WEIGHT = 2.0  # %: top up or flag below; a new name starts at least here
STALE_DAYS = 365
SECTOR_CAP = 25.0  # % a buy may not take a sector above (Klarman: diversify across unrelated business risks)
COUNTRY_CAP = 35.0  # % a buy may not take a country above (China and Hong Kong count as one)
TIE_BAND_PTS = 1.0  # new-money P50 points within which buys are treated as equal (then chosen by P10)
ALLOC_STEP = 0.25  # %: the round size in which tied names are filled
# A switch may lower the portfolio's simulated P10 by at most this: the P10 of 3000 draws, and the difference of two
# portfolios' P10 on the same draws, have a standard error of about 0.16 points; "no worse" within it is noise.
PORT_P10_TOL = 0.25
FLAT_BAR_PTS = 1.5  # points a switch must still add with no multiple moving (half the switch bar)
TRADE_COST_PCT = 1.0  # % of each side traded: the broker's fee, 1% to buy and 1% to sell (user, Dec 13, 2026)
MAX_SELLS = 2  # sales (and trims) per review: rules 1-6 up to it, rule 7 fills the rest (user, Dec 15, 2026)
FORCE_SALES = True  # rule 7: fill the sale limit even below the bar (user, Dec 15, 2026)
MAX_BUYS = 2  # at most this many names bought or added to per review (user, Dec 13, 2026)
MIN_TRADE_PCT = 0.5  # %: no net buy below this
NOISE_PTS = 1.5  # appraisal noise, sd of a shift to each name's figures, for the robustness check
NOISE_DRAWS = 200
FRAGILE = 0.7  # a sale that fires in fewer draws than this is fragile
BUYABLE = ("OUTPERFORM CANDIDATE", "WATCH")
INDEX = "INDEX"  # the index fund (Dec 14, 2026): the default a single name must beat with new money
INDEX_MARGIN_PTS = FLAT_BAR_PTS  # new-money P50 points a single name must add over the index fund
# Option C, derisk (user, Dec 14–15, 2026): buys from OUTPERFORM CANDIDATEs plus close, justified WATCH names
# (`price_to_max <= DERISK_WATCH_MAX_RATIO` and beating the index fund by `INDEX_MARGIN_PTS + spread`), chosen to
# raise the portfolio's own simulated P10 most, never leaving its P50 lower.
DERISK_STEP = 1.0  # %: the round size in which the derisk option places money
DERISK_BAR_PTS = 0.5  # portfolio P10 points a derisk switch must add (twice the ~0.2-point noise of the difference)
DERISK_WATCH_MAX_RATIO = 1.15  # max price / max buy for a WATCH name to enter Option C (must also beat INDEX hurdle)
LIVE_TOP = 25  # buy-universe names priced live, chosen on the stored price first
EPS = 1e-9


# ---------------------------------------------------------------- input and tickers


def read_input(path: Path) -> tuple[list[dict], float]:
    """The holdings and the cash weight, %."""
    rows, cash = [], 0.0
    with open(path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            t = (r.get("ticker") or "").strip()
            w = _pct(r.get("weight_pct"))
            if t.upper() == "CASH":
                cash += w
            elif t:
                rows.append({"symbol": t, "name": (r.get("name") or "").strip(), "weight": w,
                             "gain": _pct(r.get("gain_pct"))})  # fmt: skip
    return rows, cash


def _pct(v) -> float:
    s = str(v or "0").strip().replace("%", "").replace(",", ".")
    return float(s) if s else 0.0


_SUFFIX = re.compile(
    r"\b(plc|inc|corp|corporation|ltd|limited|holdings?|group|co|company|n\.?v|s\.?a|a/s|ag|asa|ab|se|ao|adr|the|"
    r"ord|orde?|gbp\S*|nok\S*)\b\.?"
)  # fmt: skip


def norm_name(s: str) -> str:
    s = _SUFFIX.sub(" ", (s or "").lower().replace("-", " "))
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", s).split())


def known_tickers() -> dict[str, str]:
    """Pipeline ticker -> name, from the pipeline's ranked parquets (with CSV fallback) and outperform-15y history."""
    out: dict[str, str] = {}
    for p in PIPELINE_PARQUETS:
        if p.is_file():
            import pandas as pd

            try:
                df = pd.read_parquet(p, columns=["Ticker", "shortName"])
                for t, n in zip(df["Ticker"], df["shortName"], strict=False):
                    out.setdefault(str(t), str(n))
            except Exception:
                pass
    for p in PIPELINE_CSVS:
        if p.is_file():
            import pandas as pd

            df = pd.read_csv(p, usecols=["Ticker", "shortName"])
            for t, n in zip(df["Ticker"], df["shortName"], strict=False):
                out.setdefault(str(t), str(n))
    for r in history_rows().values():
        out.setdefault(r["ticker"], r.get("name") or "")
    return out


def resolve(symbol: str, name: str, known: dict[str, str]) -> list[str]:
    """Pipeline tickers that may be `symbol`: exact, then the root before the exchange suffix, then the name."""
    target = norm_name(name)
    roots = [t for t in known if t.split(".")[0].upper() == symbol.upper()]  # the exact symbol included
    if len(roots) > 1 and target:  # the same symbol on several exchanges (ACME, ACME.L): the name decides
        sim = sorted(((difflib.SequenceMatcher(None, target, norm_name(known[t])).ratio(), t) for t in roots),
                     reverse=True)  # fmt: skip
        if sim[0][0] >= 0.6 and sim[0][0] - sim[1][0] >= 0.1:
            return [sim[0][1]]
    by_name = {norm_name(n): t for t, n in known.items() if n}
    close = [by_name[m] for m in difflib.get_close_matches(target, list(by_name), n=3, cutoff=0.75)] if target else []
    if len(roots) == 1:
        return roots
    if roots:
        both = [t for t in roots if t in close]
        return both[:1] if both else roots
    if len(close) > 1:  # one clear winner on the name is enough
        r = [difflib.SequenceMatcher(None, target, norm_name(known[t])).ratio() for t in close]
        if r[0] >= 0.9 and r[0] - r[1] >= 0.1:
            return close[:1]
    return close


def resolve_all(rows: list[dict], known: dict[str, str]) -> tuple[dict[str, str], dict[str, list[str]]]:
    cache = json.loads(TICKERS.read_text(encoding="utf-8")) if TICKERS.is_file() else {}
    unresolved = {}
    for r in rows:
        if r["symbol"] in cache:
            continue
        hits = resolve(r["symbol"], r["name"], known)
        if len(hits) == 1:
            cache[r["symbol"]] = hits[0]
        else:
            unresolved[r["symbol"]] = hits
    return cache, unresolved


# ---------------------------------------------------------------- the stored appraisals


def history_rows() -> dict[str, dict]:
    if not HISTORY.is_file():
        return {}
    with open(HISTORY, encoding="utf-8", newline="") as f:
        return {r["ticker"]: r for r in csv.DictReader(f)}


def load(ticker: str) -> tuple[dict, dict] | None:
    a, r = WORK / f"{ticker}_appraisal.json", WORK / f"{ticker}_reveal.json"
    if not (a.is_file() and r.is_file()):
        return None
    app, rev = json.loads(a.read_text(encoding="utf-8")), json.loads(r.read_text(encoding="utf-8"))
    return {**app, "retained": rev.get("retained_terms")}, rev  # the engine's retained cash, as the reveal set it


def price_of(ticker: str, rev: dict, offline: bool) -> tuple[float, str]:
    """(price in USD, its source and date)."""
    if not offline:
        import reveal  # outperform-15y's, on the path through horizon

        p, at = reveal.live_price_usd(ticker, rev.get("currency"))
        if p and p > 0:
            return p, f"live {at:%Y-%m-%d}" if at is not None else "live"
    return float(rev["price_usd"]), f"stored {str(rev.get('price_at', ''))[:10]}"


def age_days(app: dict, today: datetime) -> float:
    try:
        return (today - datetime.fromisoformat(str(app["written_at"])[:19])).days
    except (KeyError, ValueError):
        return math.inf


def shrink_pts(reveal: dict, lens: str | None) -> float:
    """The winner's-curse correction the reveal stored for the governing lens: the shrunk 15-year base IRR less the
    unshrunk one, points a year (0 when not stored). Applied to every name's 6-year figures, held or not, so that
    names picked as the best of many noisy appraisals do not win on their noise."""
    lv = (reveal.get("lenses") or {}).get(lens or "", {})
    s, b = (lv.get("shrunk") or {}).get("base_irr"), (lv.get("irr") or {}).get("base")
    return float(s) - float(b) if isinstance(s, (int, float)) and isinstance(b, (int, float)) else 0.0


def _shift(q: dict, d: float) -> dict:
    return {k: v + d for k, v in q.items()}


def ungraded(row: dict) -> bool:
    """The pipeline's moat and management grade is still pending: the business gate rested on no grade."""
    return "fq grade" in str(row.get("pending") or "")


def impaired(app: dict) -> list[str]:
    """The thesis gates that failed (forensic, business); Year-10 is a valuation matter, not impairment."""
    gates = app.get("gates") or {}
    return [g for g in ("forensic", "business") if str(gates.get(g, "")).lower() == "fail"]


# ---------------------------------------------------------------- the rules


def group_keys(meta: dict) -> list[tuple[str, str, float]]:
    """The capped groups a name belongs to: (field, value, cap)."""
    out = []
    if meta.get("country"):
        out.append(("country", country_group(meta["country"]), COUNTRY_CAP))
    if meta.get("sector"):
        out.append(("sector", meta["sector"], SECTOR_CAP))
    return out


def country_group(c: str) -> str:
    """Countries that share one political and currency risk count as one."""
    return "China / Hong Kong" if c in ("China", "Hong Kong", "Macau") else c


def group_weights(weights: dict[str, float], meta: dict[str, dict]) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for t, v in weights.items():
        for f, g, _ in group_keys(meta.get(t, {})):
            out[(f, g)] = out.get((f, g), 0.0) + v
    return out


def _spread(x: dict) -> float:
    """Country equity risk spread (%, from outperform-15y's reveal); 0 for the index fund or when absent."""
    return 0.0 if x.get("ticker") == INDEX else float(x.get("spread") or 0.0)


def _adj_p50(x: dict) -> float:
    """Spread-adjusted new-money P50 used for ranking and the index hurdle (displayed P50 stays raw)."""
    return x["new"]["p50"] - _spread(x)


def allocate(amount: float, targets: list[dict], room: dict[str, float], held: dict[str, float],
             meta: dict[str, dict] | None = None, chosen: set[str] | None = None,
             max_names: int | None = None, fixed: float = 0.0) -> tuple[list[tuple], float]:  # fmt: skip
    """Water-filling: the names whose spread-adjusted new-money P50 is within `TIE_BAND_PTS` of the best still open
    share the money in rounds of `ALLOC_STEP`; as they fill, the next names join. Each name up to its room and to what
    its country and sector caps leave (a buy never takes a group above its cap; a group already above it gets no buys);
    a name not yet held takes at least MIN_WEIGHT. With `max_names`, the money goes to the names in `chosen` (already
    bought in this review) and to at most `max_names - len(chosen)` others. Returns ([(ticker, amount)], what could not
    be placed), leaving `room` and `held` untouched. `targets` are in order of preference (`rank`)."""
    meta = meta or {}
    chosen = set(chosen or ())
    free = math.inf if max_names is None else max(max_names - len(chosen), 0)
    gw = group_weights(held, meta)
    # the limits are shares of the whole portfolio after today's tax, the positions held fixed (`--fixed`) included
    scale = (sum(held.values()) + amount + fixed) / 100
    out: dict[str, float] = {}
    left = amount
    open_ = list(targets)

    def capacity(x: str, keys) -> float:
        lim = (room.get(x, 0.0) if x == INDEX else min(room.get(x, 0.0), MAX_WEIGHT * scale - held.get(x, 0.0))) - out.get(x, 0.0)
        return min([lim] + [cap * scale - gw.get((f, g), 0.0) for f, g, cap in keys])

    while left > EPS and open_:
        if free <= 0:
            open_ = [t for t in open_ if t["ticker"] in chosen or t["ticker"] in out]
            if not open_:
                break
        top = max(_adj_p50(t) for t in open_)
        for t in [t for t in open_ if _adj_p50(t) >= top - TIE_BAND_PTS]:
            if left <= EPS:
                break
            x = t["ticker"]
            if x not in chosen and x not in out and free <= 0:
                continue
            keys = group_keys(meta.get(x, {}))
            new = held.get(x, 0.0) + out.get(x, 0.0) <= EPS
            take = min(capacity(x, keys), left, MIN_WEIGHT if new else ALLOC_STEP)
            if take <= EPS or (new and take < MIN_WEIGHT - EPS):
                open_.remove(t)
                continue
            if x not in chosen and x not in out:
                free -= 1
            out[x] = out.get(x, 0.0) + take
            left -= take
            for f, g, _ in keys:
                gw[(f, g)] = gw.get((f, g), 0.0) + take
    if left > EPS:  # no room within the country and sector caps: names already held, up to the size limit only
        for t in targets:
            x = t["ticker"]
            if x not in chosen and x not in out and free <= 0:
                continue
            cap = room.get(x, 0.0) if x == INDEX else min(room.get(x, 0.0), MAX_WEIGHT * scale - held.get(x, 0.0))
            take = min(cap - out.get(x, 0.0), left)
            if take > EPS and held.get(x, 0.0) > EPS:
                if x not in chosen and x not in out:
                    free -= 1
                out[x] = out.get(x, 0.0) + take
                left -= take
    return list(out.items()), max(left, 0.0)


def allocate_derisk(amount: float, targets: list[dict], room: dict[str, float], held: dict[str, float],
                    meta: dict[str, dict] | None, chosen: set[str] | None, max_names: int | None, fixed: float,
                    wealth, base: float, floor_p50: float) -> tuple[list[tuple], float, object]:  # fmt: skip
    """Option C's placement: `amount` (held as cash in `wealth`, the portfolio's wealth draws) goes in rounds of
    `DERISK_STEP` (a new name's first round `MIN_WEIGHT`) to the name whose round raises the portfolio's simulated P10
    most per point placed, among the rounds that keep its P50 at or above `floor_p50` (when none does, the round that
    lowers it least). Limits as `allocate`: room, `MAX_WEIGHT`, the sector and country caps, at most `max_names`
    names beside `chosen`. Returns ([(ticker, amount)], what could not be placed, the wealth draws after)."""
    meta = meta or {}
    chosen = set(chosen or ())
    free = math.inf if max_names is None else max(max_names - len(chosen), 0)
    gw = group_weights(held, meta)
    scale = (sum(held.values()) + amount + fixed) / 100
    cg = horizon.cash_growth()
    gro = {t["ticker"]: horizon.growth(t["draws_new"]) for t in targets}
    out: dict[str, float] = {}
    left, m = amount, wealth
    while left > EPS:
        now = horizon.wealth_q(m, base)
        best = None
        for t in targets:
            x = t["ticker"]
            if x not in chosen and x not in out and free <= 0:
                continue
            keys = group_keys(meta.get(x, {}))
            cap = min([min(room.get(x, 0.0), MAX_WEIGHT * scale - held.get(x, 0.0)) - out.get(x, 0.0)]
                      + [c * scale - gw.get((f, g), 0.0) for f, g, c in keys])  # fmt: skip
            new = held.get(x, 0.0) + out.get(x, 0.0) <= EPS
            take = min(cap, left, max(DERISK_STEP, MIN_WEIGHT) if new else DERISK_STEP)
            if take <= EPS or (new and take < MIN_WEIGHT - EPS):
                continue
            mm = m + take * (gro[x] - cg)
            q = horizon.wealth_q(mm, base)
            ok = q["p50"] >= floor_p50 - EPS
            score = (ok, (q["p10"] - now["p10"]) / take if ok else q["p50"])
            if best is None or score > best[0]:
                best = (score, x, take, mm, keys)
        if best is None:
            break
        _, x, take, m, keys = best
        if x not in chosen and x not in out:
            free -= 1
        out[x] = out.get(x, 0.0) + take
        left -= take
        for f, g, _ in keys:
            gw[(f, g)] = gw.get((f, g), 0.0) + take
    return list(out.items()), max(left, 0.0), m


def rank(names: list[dict]) -> list[dict]:
    """Order of preference for new money: the names within `TIE_BAND_PTS` of the best spread-adjusted P50 first, by
    their P10 (with two buys at most, a tie the appraisals cannot split is decided on the bear case), then the rest by
    spread-adjusted P50."""
    if not names:
        return []
    top = max(_adj_p50(x) for x in names)
    band = sorted((x for x in names if _adj_p50(x) >= top - TIE_BAND_PTS), key=lambda x: -x["new"]["p10"])
    rest = sorted((x for x in names if _adj_p50(x) < top - TIE_BAND_PTS), key=lambda x: -_adj_p50(x))
    return band + rest


def _blend(plan: list[tuple], by: dict[str, dict], key: str, field: str = "new") -> float:
    """The wealth-weighted after-tax IRR, %, of where `plan` puts the money (new money)."""
    tot = sum(a for _, a in plan)
    m = sum(a * (1 + by[t][field][key] / 100) ** horizon.YEARS for t, a in plan) / tot
    return (m ** (1 / horizon.YEARS) - 1) * 100


def decide(
    holdings: list[dict],
    cash: float,
    universe: list[dict],
    meta: dict[str, dict] | None = None,
    bar: float | None = None,
    fixed: float = 0.0,
    objective: str = "return",
    force: bool | None = None,
) -> dict:
    """Apply the rules. `holdings`: dicts with ticker, weight, gain, hold/new (P10/P50/P90), impaired, stale.
    `universe`: buyable names not held, with new (P10/P50/P90); empty = only add to holdings (option B).
    `bar`: the switch bar (default SWITCH_BAR_PTS). At most MAX_SELLS sales (impaired first, then trims, then the
    switches worth most: weight x edge) and MAX_BUYS names bought. Returns actions, trades, net orders, the weights
    after, tax and trading costs. The money to buy with is net of the trading cost of both sides (`pool`), so the
    weights after sum to 100 less tax and costs.
    `objective` "derisk" (option C): rules 1-4 as above; rule 5 places the money with `allocate_derisk` (the largest
    rise of the portfolio's simulated P10, its P50 kept at or above keep-as-is); rule 6 sells a whole holding only when
    moving its money that way raises the portfolio's P10 by `DERISK_BAR_PTS` after tax and fees, its P50 no lower.
    Never into the index fund: the picks come from the outperform candidates. Without draws (synthetic figures) the
    option falls back to the return rules, and says so (`derisk_fallback`).
    `force` (rule 7; default `FORCE_SALES`): fill the sale limit with whole holdings, the best net edge first, even below the bar; False gives
    the rules-only plan (the robustness check uses it)."""
    bar = SWITCH_BAR_PTS if bar is None else bar
    force = FORCE_SALES if force is None else force
    c = TRADE_COST_PCT / 100
    by = {h["ticker"]: h for h in holdings} | {u["ticker"]: u for u in universe}
    w = {h["ticker"]: h["weight"] for h in holdings}
    pool, tax, actions, trades = cash * (1 - c), 0.0, {}, []
    costs = cash * c

    def sell(t: str, amount: float, rule: str, why: str) -> None:
        nonlocal pool, tax, costs
        tx = horizon.tax_on_sale(amount, by[t]["gain"], tax_pct=horizon.gain_tax_of(t))
        w[t] -= amount
        net = amount - tx - amount * c
        pool += net * (1 - c)
        costs += amount * c + net * c
        tax += tx
        trades.append({"ticker": t, "side": "sell", "weight": amount, "tax": tx, "rule": rule, "why": why})

    n_sells = 0
    for h in sorted(holdings, key=lambda h: h["hold"]["p50"]):  # the worst first, if the order limit binds
        t = h["ticker"]
        if h["impaired"]:
            if n_sells < MAX_SELLS:
                sell(t, w[t], "1 impaired", f"gate failed: {', '.join(h['impaired'])}")
                actions[t] = ("SELL", "1 impaired")
                n_sells += 1
            else:
                actions[t] = ("SELL next review", "1 impaired; order limit")
        elif h["stale"]:
            actions[t] = ("RE-APPRAISE", "2 stale")
    frozen = {t for t in actions}

    for h in sorted(holdings, key=lambda h: -w[h["ticker"]]):
        t = h["ticker"]
        if t not in frozen and t != INDEX and w[t] > MAX_WEIGHT + EPS:
            if n_sells < MAX_SELLS:
                sell(t, w[t] - MAX_WEIGHT, "3 size limit", f"above {MAX_WEIGHT:g}%")
                actions[t] = ("TRIM", "3 size limit")
                n_sells += 1
            else:
                actions[t] = ("TRIM next review", "3 size limit; order limit")

    live = [h for h in holdings if h["ticker"] not in frozen and w[h["ticker"]] > EPS]
    tot = sum(w[h["ticker"]] for h in live) or 1.0
    port_p50 = sum(w[h["ticker"]] * h["hold"]["p50"] for h in live) / tot
    limit = {INDEX: 100.0}  # the index fund is already spread: no size limit
    room = {h["ticker"]: max(0.0, limit.get(h["ticker"], MAX_WEIGHT) - w[h["ticker"]]) for h in live} | {
        u["ticker"]: limit.get(u["ticker"], MAX_WEIGHT) for u in universe
    }
    buys: dict[str, float] = {}

    def buy(t: str, amount: float, rule: str, why: str) -> None:
        nonlocal pool
        room[t] = room.get(t, 0.0) - amount
        buys[t] = buys.get(t, 0.0) + amount
        pool -= amount
        trades.append({"ticker": t, "side": "buy", "weight": amount, "tax": 0.0, "rule": rule, "why": why})

    for h in live:  # 4. a small holding is added to only as one of the best buys (rules 5 and 6), never on its own
        if w[h["ticker"]] < MIN_WEIGHT - EPS:
            actions.setdefault(h["ticker"], ("HOLD (small)", "4 minimum size"))

    index_p50 = by[INDEX]["new"]["p50"] if INDEX in by else -math.inf

    def targets(exclude: set[str]) -> list[dict]:
        """Where money may go: names with room, a single name only when it beats the index fund by
        `INDEX_MARGIN_PTS` plus its country risk spread."""
        ok = [by[t] for t in room if t not in exclude and room[t] > EPS]
        return rank([x for x in ok if x["ticker"] == INDEX or _adj_p50(x) >= index_p50 + INDEX_MARGIN_PTS])

    sold = set(frozen)

    def place(amount: float, rule: str, why: str, exclude: set[str]) -> None:
        held = {t: w.get(t, 0.0) + buys.get(t, 0.0) for t in by}
        tg = targets(exclude)
        if not tg:
            return
        plan, left = allocate(amount, tg, room, held, meta, set(buys), MAX_BUYS, fixed)
        if left > EPS:  # the chosen names are at their limits: the best of them takes the rest, above the limit, so
            got = [x for x, _ in plan] + list(buys)  # the portfolio stays fully invested within MAX_BUYS names
            best = next((x["ticker"] for x in tg if x["ticker"] in got), None)
            best = best or next((x["ticker"] for x in tg if held.get(x["ticker"], 0.0) > EPS), tg[0]["ticker"])
            plan.append((best, left))
        for t, a in plan:
            buy(t, a, rule, why)

    base = 100 - fixed
    keep = _wealth_rate({h["ticker"]: h["weight"] for h in holdings}, {}, by, cash, base=base)

    def wealth_now() -> object:
        """The portfolio's wealth draws as it stands in this review: kept shares, buys, the pool as cash."""
        return _wealth(w, buys, by, pool)

    def targets_d(exclude: set[str]) -> list[dict]:
        """Where option C may put money: the outperform candidates and holdings with room, never the index fund."""
        return [by[t] for t in room if t not in exclude and t != INDEX and room[t] > EPS]

    def place_derisk(amount: float, rule: str, why: str, exclude: set[str], floor: float) -> None:
        held = {t: w.get(t, 0.0) + buys.get(t, 0.0) for t in by}
        tg = targets_d(exclude)
        if not tg:
            return
        plan, left, _ = allocate_derisk(amount, tg, room, held, meta, set(buys), MAX_BUYS, fixed, wealth_now(),
                                        base, floor)  # fmt: skip
        if left > EPS:  # the chosen names are at their limits: the one with the best bear case takes the rest
            got = [x for x, _ in plan] + list(buys)
            pick = [by[x] for x in got if x != INDEX] or [x for x in tg if held.get(x["ticker"], 0.0) > EPS] or tg
            plan.append((max(pick, key=lambda x: x["new"]["p10"])["ticker"], left))
        for t, a in plan:
            buy(t, a, rule, why)

    derisk = (
        objective == "derisk"
        and wealth_now() is not None
        and all(x.get("draws_new") is not None for x in targets_d(set()))
    )
    if pool > EPS:
        if derisk:
            floor = keep["p50"]
            if n_sells > 0:
                m0 = wealth_now()
                held0 = {t: w.get(t, 0.0) + buys.get(t, 0.0) for t in by}
                tg0 = targets_d(sold)
                if tg0:
                    _, _, m_hi = allocate_derisk(pool, tg0, room, held0, meta, set(buys), MAX_BUYS, fixed, m0, base, math.inf)
                    if horizon.wealth_q(m_hi, base)["p50"] < keep["p50"] - EPS:
                        floor = horizon.wealth_q(m0, base)["p50"]
            place_derisk(pool, "5 fully invested (derisk)", "cash and proceeds to the largest rise of the portfolio's "
                         "simulated P10, its P50 no lower than keep as is", sold, floor)  # fmt: skip
        else:
            place(pool, "5 fully invested", "cash and proceeds to the best 6-year after-tax P50", sold)

    def derisk_switches(gated: bool = True) -> list[tuple]:
        """Option C's switches that clear `DERISK_BAR_PTS`, the largest rise of the portfolio's P10 first:
        (rise, holding, plan, (p10, p50) before, (p10, p50) after). `gated` False (rule 7): every switch whose money
        can be placed, stale holdings excepted."""
        out = []
        m_now = wealth_now()
        q_now = horizon.wealth_q(m_now, base)
        for h in live:
            t = h["ticker"]
            if t in sold or t in buys or w[t] <= EPS or h.get("draws_hold") is None or t == INDEX:
                continue
            tg = targets_d(sold | {t})
            if not tg:
                continue
            gtax = horizon.gain_tax_of(t)
            amount = (w[t] - horizon.tax_on_sale(w[t], h["gain"], tax_pct=gtax) - w[t] * c) * (1 - c)
            m_wo = m_now - w[t] * horizon.growth(h["draws_hold"]) + amount * horizon.cash_growth()
            held = {x: w.get(x, 0.0) + buys.get(x, 0.0) for x in by} | {t: 0.0}
            plan, left, m_after = allocate_derisk(amount, tg, room, held, meta, set(buys), MAX_BUYS, fixed, m_wo,
                                                  base, q_now["p50"])  # fmt: skip
            if left > EPS or not plan:
                continue
            q = horizon.wealth_q(m_after, base)
            rise = q["p10"] - q_now["p10"]
            if not gated or (rise >= DERISK_BAR_PTS and q["p50"] >= q_now["p50"] - EPS):
                out.append((rise, h, plan, (q_now["p10"], q_now["p50"]), (q["p10"], q["p50"])))
        return sorted(out, key=lambda x: -x[0])

    def port_p10(kept: dict[str, float], bought: dict[str, float]) -> float | None:
        q = _portfolio_q(kept, bought, by, pool, 100 - fixed)
        return q["p10"] if q else None

    def switches(chosen: set[str], fresh: bool = False, gated: bool = True) -> list[tuple]:
        """The switches that clear the bar, worth most first: (worth, adv, holding, plan, p50, p10, flat, port).
        `port`: the portfolio's simulated P10 (before, after), or None without draws. `fresh`: as at the next review:
        new buy slots, into names not already bought in this review. `gated` False (rule 7): every switch whose money
        can be placed, the index fund excepted, whatever its edge."""
        out = []
        before = port_p10(w, buys)
        for h in live:
            t = h["ticker"]
            if t in sold or t in buys or w[t] <= EPS or (not gated and t == INDEX):
                continue
            tg = targets(sold | {t})
            if fresh:
                tg = [x for x in tg if x["ticker"] not in buys]
            if not tg:
                continue
            gtax = horizon.gain_tax_of(t)
            amount = (w[t] - horizon.tax_on_sale(w[t], h["gain"], tax_pct=gtax) - w[t] * c) * (1 - c)
            held = {x: w.get(x, 0.0) + buys.get(x, 0.0) for x in by} | {t: 0.0}
            plan, left = allocate(amount, tg, room, held, meta, chosen, MAX_BUYS, fixed)
            if left > EPS or not plan:  # a switch needs somewhere to put all the money within the limits
                continue
            sw = functools.partial(horizon.switch_irr, gain_old_pct=h["gain"], tax_pct=gtax, cost_pct=TRADE_COST_PCT)
            p50, p10 = sw(_blend(plan, by, "p50")), sw(_blend(plan, by, "p10"))
            adv = p50 - h["hold"]["p50"]
            # robust to timing: with no multiple moving at all in 6 years, the switch must still gain FLAT_BAR_PTS
            flat = sw(_blend(plan, by, "entry", "new_rerating")) - h["rerating"]["entry"]
            tot_plan = sum(a for _, a in plan) or 1.0
            buy_spread = sum(a * _spread(by[x]) for x, a in plan) / tot_plan
            spread_step = max(0.0, buy_spread - _spread(h))
            if gated and not (adv >= bar + spread_step and p10 >= h["hold"]["p10"] and flat >= FLAT_BAR_PTS):
                continue
            # the portfolio's own bad case must be no worse: the name's P10 alone gives no credit for spreading the
            # money, and no debit for piling it into names that fall together
            port = None
            if before is not None:
                bought = dict(buys)
                for x, a in plan:
                    bought[x] = bought.get(x, 0.0) + a
                after = port_p10({**w, t: 0.0}, bought)
                if after is not None:
                    if gated and after < before - PORT_P10_TOL:
                        continue
                    port = (before, after)
            # worth: the edge times the money moved; a forced sale (rule 7) goes by the edge alone
            out.append((adv * w[t] if gated else adv, adv, h, plan, p50, p10, flat, port))
        return sorted(out, key=lambda x: -x[0])

    def why_of(adv, h, plan, p50, p10, flat, port) -> str:
        names = [x for x, _ in sorted(plan, key=lambda p: -p[1])]
        pp = f"; portfolio P10 {port[0]:.1f}% -> {port[1]:.1f}%" if port else ""
        return (f"after-tax 6y P50 {h['hold']['p50']:.1f}% -> {p50:.1f}% ({adv:+.1f} pts), "
                f"P10 {h['hold']['p10']:.1f}% -> {p10:.1f}%; with no rerating {flat:+.1f} pts{pp}; into "
                f"{', '.join(names)}")  # fmt: skip

    # 6, option C: derisk switches, the largest rise of the portfolio's P10 first, while the sale limit allows
    while derisk and n_sells < MAX_SELLS:
        cands = derisk_switches()
        if not cands:
            break
        rise, h, plan, (p10a, p50a), (p10b, p50b) = cands[0]
        t = h["ticker"]
        names = ", ".join(x for x, _ in sorted(plan, key=lambda p: -p[1]))
        sell(t, w[t], "6 derisk", f"portfolio P10 {p10a:.1f}% -> {p10b:.1f}% (+{rise:.1f} pts), P50 {p50a:.1f}% -> "
                                  f"{p50b:.1f}%, after tax and fees; into {names}")  # fmt: skip
        actions[t] = ("SELL (derisk)", "6 derisk")
        n_sells += 1
        sold.add(t)
        room.pop(t, None)
        place_derisk(pool, "6 derisk", f"proceeds of {t}", sold, p50a)

    # 6. switches: the one worth most, one at a time, while one clears the bar and the sale limit allows
    while not derisk and n_sells < MAX_SELLS:
        cands = switches(set(buys))
        if not cands:
            break
        _, adv, h, plan, p50, p10, flat, port = cands[0]
        t = h["ticker"]
        sell(t, w[t], "6 superior opportunity", why_of(adv, h, plan, p50, p10, flat, port))
        actions[t] = ("SELL (switch)", "6 superior opportunity")
        n_sells += 1
        sold.add(t)
        room.pop(t, None)
        place(pool, "6 superior opportunity", f"proceeds of {t}", sold)
    # 7. forced sales (user, Dec 15, 2026): fill the sale limit with whole holdings, the best net edge first, even
    # below the bar; stale holdings were frozen above and the index fund is skipped
    while force and n_sells < MAX_SELLS:
        if derisk:
            cands = derisk_switches(gated=False)
            if not cands:
                break
            rise, h, plan, (p10a, p50a), (p10b, p50b) = cands[0]
            t = h["ticker"]
            names = ", ".join(x for x, _ in sorted(plan, key=lambda p: -p[1]))
            sell(t, w[t], "7 forced sale", f"below the bar: portfolio P10 {p10a:.1f}% -> {p10b:.1f}% ({rise:+.1f} "
                                            f"pts), P50 {p50a:.1f}% -> {p50b:.1f}%, after tax and fees; into {names}")  # fmt: skip
            sold.add(t)
            room.pop(t, None)
            place_derisk(pool, "7 forced sale", f"proceeds of {t}", sold, -math.inf)
        else:
            cands = switches(set(buys), gated=False)
            if not cands:
                break
            _, adv, h, plan, p50, p10, flat, port = cands[0]
            t = h["ticker"]
            sell(t, w[t], "7 forced sale", "below the bar: " + why_of(adv, h, plan, p50, p10, flat, port))
            sold.add(t)
            room.pop(t, None)
            place(pool, "7 forced sale", f"proceeds of {t}", sold)
        actions[t] = ("SELL (forced)", "7 forced sale")
        n_sells += 1

    # what the sale limit holds back: switches that clear the bar on their own (fresh buys), for the next review
    waiting = []
    for _, adv, h, plan, p50, p10, flat, port in [] if derisk else switches(set(), fresh=True):
        actions[h["ticker"]] = ("SWITCH next review", "6; order limit")
        waiting.append({"ticker": h["ticker"], "weight": w[h["ticker"]], "adv": adv,
                        "why": why_of(adv, h, plan, p50, p10, flat, port)})  # fmt: skip

    # minimum order: a net buy below MIN_TRADE_PCT goes to the largest buy instead
    small = [t for t, v in buys.items() if EPS < v < MIN_TRADE_PCT - EPS]
    if small and len(small) < len(buys):
        for t in small:
            to = max((x for x in buys if x not in small), key=lambda x: buys[x])
            v = buys.pop(t)
            buys[to] += v
            trades.append({"ticker": t, "side": "buy", "weight": -v, "tax": 0.0, "rule": "minimum order",
                           "why": f"below {MIN_TRADE_PCT:g}%: moved to {to}"})  # fmt: skip
            trades.append({"ticker": to, "side": "buy", "weight": v, "tax": 0.0, "rule": "minimum order",
                           "why": f"from {t}"})  # fmt: skip

    for h in holdings:
        actions.setdefault(h["ticker"], ("HOLD", "no rule fired"))
    for t in buys:
        if t not in w:
            actions[t] = ("BUY (new)", "5/6")
        elif actions.get(t, ("",))[0] in ("HOLD", "HOLD (small)"):
            actions[t] = ("ADD", "5/6")

    after = {t: w.get(t, 0.0) + buys.get(t, 0.0) for t in set(w) | set(buys)}
    after = {t: v for t, v in after.items() if v > EPS}
    net = {t: buys.get(t, 0.0) - (h["weight"] - w[t]) for h in holdings for t in [h["ticker"]]}
    net |= {t: v for t, v in buys.items() if t not in w}
    net = {t: v for t, v in net.items() if abs(v) > EPS}
    return {"actions": actions, "trades": trades, "net": net, "weights_after": after, "tax": tax, "costs": costs,
            "waiting": waiting, "limit_bound": "sells" if n_sells >= MAX_SELLS else "buys",
            "cash_left": max(pool, 0.0),
            "portfolio_p50_hold": port_p50,
            "fixed": fixed, "objective": objective, "derisk_fallback": objective == "derisk" and not derisk,
            "before": keep,
            "after": _wealth_rate(w, buys, by, 0.0, pool, base=base)}  # fmt: skip


def _wealth(kept: dict, buys: dict, by: dict, cash: float = 0.0):
    """The portfolio's wealth draws after 6 years (`horizon.wealth_draws`): kept shares on their hold draws, buys on
    their new-money draws, `cash` at the cash rate. None when a name has no draws."""
    parts, n = [], None
    for src, field in ((kept, "draws_hold"), (buys, "draws_new")):
        for t, v in src.items():
            d = by[t].get(field)
            if d is None:
                if v > EPS:
                    return None
                continue
            n = len(d)
            if v > EPS:
                parts.append((v, d))
    return horizon.wealth_draws(parts, cash, n=n)


def _portfolio_q(kept: dict, buys: dict, by: dict, cash: float = 0.0, base: float = 100.0) -> dict | None:
    """The portfolio's own simulated P10 / P50 / P90 (`horizon.portfolio_q`) on today's value of `base` (100 less the
    positions held fixed, which have no figures: the return is the traded part's): kept shares on
    their hold draws, buys on their new-money draws, all drawn on the run's shared factors. None when a name has no
    draws (synthetic figures)."""
    parts = []
    for src, field in ((kept, "draws_hold"), (buys, "draws_new")):
        for t, v in src.items():
            if v > EPS:
                d = by[t].get(field)
                if d is None:
                    return None
                parts.append((v, d))
    return horizon.portfolio_q(parts, cash, base=base)


def _wealth_rate(kept: dict, buys: dict, by: dict, cash: float, cash_left: float = 0.0, base: float = 100.0) -> dict:
    """The portfolio's 6-year after-tax IRR on today's value of `base` (100 less the positions held fixed): kept shares at their hold figures, buys at
    new-money figures. `p10`/`p50`/`p90` are the portfolio's own simulated percentiles (`method` "portfolio"), or,
    without draws, the names' percentiles weighted (`method` "weighted"). `weighted_p10`/`weighted_p50` are always
    the weighted figures, which give no credit for spreading the money: the gap to `p10` is that credit."""
    n = horizon.YEARS
    c = (1 + horizon.CASH_RATE_PCT * (1 - horizon.TAX_PCT / 100) / 100) ** n
    out = {}
    for k in ("p50", "p10"):
        m = sum(v * (1 + by[t]["hold"][k] / 100) ** n for t, v in kept.items() if v > EPS)
        m += sum(v * (1 + by[t]["new"][k] / 100) ** n for t, v in buys.items())
        m += (cash + cash_left) * c
        out[f"weighted_{k}"] = ((m / base) ** (1 / n) - 1) * 100
    q = _portfolio_q(kept, buys, by, cash + cash_left, base)
    if q:
        return {**q, **out, "method": "portfolio"}
    return {"p10": out["weighted_p10"], "p50": out["weighted_p50"], **out, "method": "weighted"}


def robustness(
    holdings: list[dict],
    cash: float,
    universe: list[dict],
    meta: dict[str, dict] | None,
    res: dict,
    draws: int = NOISE_DRAWS,
    sd: float = NOISE_PTS,
    seed: int = 1,
    fixed: float = 0.0,
) -> dict:
    """Report only, changes no trade. Reruns the rules `draws` times with every name's figures shifted by one normal
    draw (sd `sd` points; the appraisals' noise), and at switch bars one and two points higher. Returns how often each
    proposed sale fires, the fragile ones (below FRAGILE), sales that appear only under noise, and the bar variants."""
    import random

    rng = random.Random(seed)
    sells = {t["ticker"] for t in res["trades"] if t["side"] == "sell" and t["rule"] != "7 forced sale"}
    count: dict[str, int] = {}
    for _ in range(draws):
        hs, us = [dict(x) for x in holdings], [dict(x) for x in universe]  # each moved field is replaced, not edited
        for x in hs + us:
            e = rng.gauss(0, sd)
            if x["ticker"] == INDEX:  # not an appraisal: no appraisal noise (the draw is still taken, so others keep theirs)
                continue
            for f in ("hold", "new", "rerating", "new_rerating"):
                if x.get(f):
                    x[f] = {k: v + e for k, v in x[f].items()}
            for f in ("draws_hold", "draws_new"):
                if x.get(f) is not None:
                    x[f] = x[f] + e
        r = decide(hs, cash, us, meta, fixed=fixed, force=False)
        for t in {t["ticker"] for t in r["trades"] if t["side"] == "sell"}:
            count[t] = count.get(t, 0) + 1
    fires = {t: count.get(t, 0) / draws for t in sorted(sells, key=lambda t: -count.get(t, 0))}
    bars = {}
    for b in (SWITCH_BAR_PTS + 1, SWITCH_BAR_PTS + 2):
        r = decide(holdings, cash, universe, meta, bar=b, fixed=fixed, force=False)
        bars[f"{b:g}"] = {"sells": sorted({t["ticker"] for t in r["trades"] if t["side"] == "sell"}),
                          "tax": r["tax"], "after": r["after"]}  # fmt: skip
    return {"noise_pts": sd, "draws": draws, "fires": fires,
            "fragile": [t for t, v in fires.items() if v < FRAGILE],
            "noise_only": {t: n / draws for t, n in count.items() if t not in sells and n / draws >= 0.25},
            "bars": bars}  # fmt: skip


def derisk_table(holdings: list[dict], cash: float, universe: list[dict], meta: dict[str, dict] | None,
                 fixed: float = 0.0) -> dict:  # fmt: skip
    """What each place for new money does to the whole portfolio: `MIN_WEIGHT` of the portfolio put into it as new
    money, the rest of the traded part scaled down to make room (a change of mix only: no tax, no fees). For every
    buyable name (the index fund as a reference) and every holding that is neither impaired nor stale. Returns the
    portfolio's simulated P10 / P50 as it stands and one row per name, the largest rise of P10 first; empty rows
    without draws."""
    meta = meta or {}
    by = {h["ticker"]: h for h in holdings} | {u["ticker"]: u for u in universe}
    base = 100 - fixed
    m = _wealth({h["ticker"]: h["weight"] for h in holdings}, {}, by, cash)
    if m is None:
        return {"p10": None, "p50": None, "rows": []}
    q0 = horizon.wealth_q(m, base)
    names = list(universe) + [h for h in holdings if not h.get("impaired") and not h.get("stale")]
    rows = []
    for x in names:
        if x.get("draws_new") is None:
            continue
        q = horizon.wealth_q(m * (base - MIN_WEIGHT) / base + MIN_WEIGHT * horizon.growth(x["draws_new"]), base)
        mt = meta.get(x["ticker"], {})
        rows.append({"ticker": x["ticker"], "name": x.get("symbol") or x.get("name", ""),
                     "held": x["ticker"] in {h["ticker"] for h in holdings}, "verdict": x.get("verdict"),
                     "sector": mt.get("sector"), "country": country_group(mt["country"]) if mt.get("country") else None,
                     "new_p10": x["new"]["p10"], "new_p50": x["new"]["p50"],
                     "d_p10": q["p10"] - q0["p10"], "d_p50": q["p50"] - q0["p50"]})  # fmt: skip
    return {"p10": q0["p10"], "p50": q0["p50"], "rows": sorted(rows, key=lambda r: -r["d_p10"])}


def print_derisk_table(t: dict, top: int = 15) -> None:
    if not t["rows"]:
        return
    print(f"\n## Derisk table: {MIN_WEIGHT:g}% of the portfolio into each name as new money (mix only, no tax or "
          f"fees); the portfolio now P10 {t['p10']:.1f}% / P50 {t['p50']:.1f}% (simulated, names correlated)")  # fmt: skip
    print("| Ticker | Name | Held | 15y verdict | Sector | Country | New P10 / P50 | Portfolio P10 change | "
          "Portfolio P50 change |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|")
    for r in t["rows"][:top]:
        print(f"| {r['ticker']} | {r['name']} | {'yes' if r['held'] else ''} | {r['verdict']} | {r['sector'] or ''} | "
              f"{r['country'] or ''} | {_f(r['new_p10'])} / {_f(r['new_p50'])} | {r['d_p10']:+.2f} | "
              f"{r['d_p50']:+.2f} |")  # fmt: skip


# ---------------------------------------------------------------- report


def concentration(weights: dict[str, float], meta: dict[str, dict] | None = None) -> dict:
    meta = sector_country() if meta is None else meta
    out = {}
    for field, warn in (("sector", SECTOR_CAP), ("country", COUNTRY_CAP)):
        agg: dict[str, float] = {}
        for t, v in weights.items():
            k = meta.get(t, {}).get(field) or "unknown"
            k = country_group(k) if field == "country" else k
            agg[k] = agg.get(k, 0.0) + v
        out[field] = {"weights": dict(sorted(agg.items(), key=lambda x: -x[1])),
                      "warn": [k for k, v in agg.items() if v > warn and k != "unknown"]}  # fmt: skip
    return out


@functools.lru_cache(maxsize=1)
def sector_country() -> dict[str, dict]:
    import pandas as pd

    out: dict[str, dict] = {}
    want = ["Ticker", "sector", "country", "industry", "financialCurrency"]
    for p in PIPELINE_PARQUETS:
        if p.is_file():
            try:
                import pyarrow.parquet as pq

                have = set(pq.read_schema(p).names)
                cols = [c for c in want if c in have]
                df = pd.read_parquet(p, columns=cols)
                for rec in df.to_dict("records"):
                    out.setdefault(
                        rec["Ticker"],
                        {
                            "sector": _s(rec.get("sector")),
                            "country": _s(rec.get("country")),
                            "industry": _s(rec.get("industry")),
                            "financialCurrency": _s(rec.get("financialCurrency")),
                        },
                    )
            except Exception:
                pass
    for p in PIPELINE_CSVS:
        if p.is_file():
            df = pd.read_csv(p, usecols=["Ticker", "sector", "country", "industry"])
            for r in df.itertuples(index=False):
                out.setdefault(r.Ticker, {"sector": _s(r.sector), "country": _s(r.country), "industry": _s(r.industry)})
    return out


def _s(v) -> str | None:
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else str(v)


def _f(x: float) -> str:
    return "n/a" if x is None or not math.isfinite(x) else f"{x:.1f}"


OPTIONS = {
    "full": "Option A: buys from the full universe",
    "held": "Option B: only add to existing positions",
    "derisk": "Option C: derisk, the outperform candidates that raise the portfolio's bad case (P10) most",
}


GLANCE_HEADS = {"full": "A, full universe", "held": "B, add to existing", "derisk": "C, derisk"}


def glance_table(results: dict[str, dict], holdings: list[dict], universe: list[dict]) -> list[str]:
    """The options side by side, one column each, for the top of the memo and the chat (user, Dec 14, 2026: "something
    I can read at a glance"). Rows: sells, buys (company name and ticker; a held name "to X%", a new one with its 15y
    verdict; user, Dec 14, 2026), new names to research (tickers), tax + fees, the portfolio's P50 and P10 before -> after, the largest position after. Figures only from
    `results`, never recomputed in prose."""
    by = {h["ticker"]: h for h in holdings} | {u["ticker"]: u for u in universe}
    held = {h["ticker"] for h in holdings}

    def label(t: str) -> str:
        name = "Index fund" if t == INDEX else (by.get(t, {}).get("name") or "").strip()
        return f"{name} ({t})" if name else t

    rows: dict[str, list[str]] = {k: [] for k in ("Sell", "Buy", "New names to research", "Tax + fees",
                                                  "P50, middle case", "P10, bad case (1 in 10)", "Largest after")}  # fmt: skip
    for res in results.values():
        tot = sum(res["weights_after"].values()) + res.get("fixed", 0.0) or 1.0
        after = {t: v / tot * 100 for t, v in res["weights_after"].items()}
        net = [(t, v) for t, v in res["net"].items() if abs(v) > 0.005]
        sells = [f"{t} {-v:.1f}%" for t, v in sorted(net, key=lambda x: x[1]) if v < 0]
        buys, new = [], []
        for t, v in sorted(net, key=lambda x: -x[1]):
            if v <= 0:
                continue
            if t in held:
                buys.append(f"{label(t)} +{v:.1f}% (to {after.get(t, v):.1f}%)")
            else:
                verdict = by.get(t, {}).get("verdict") or ""
                buys.append(f"{label(t)} {v:.1f}% (new{', ' + verdict if verdict and t != INDEX else ''})")
                if t != INDEX:
                    new.append(t)
        b, a = res["before"], res["after"]
        top = max((x for x in after.items() if x[0] != INDEX), key=lambda x: x[1], default=None)
        rows["Sell"].append(", ".join(sells) or "nothing")
        rows["Buy"].append(", ".join(buys) or "nothing")
        rows["New names to research"].append(", ".join(new) or "none")
        rows["Tax + fees"].append(f"{res['tax']:.2f}% + {res['costs']:.2f}%")
        rows["P50, middle case"].append(f"{b['p50']:.1f}% -> **{a['p50']:.1f}%**")
        rows["P10, bad case (1 in 10)"].append(f"{b['p10']:.1f}% -> **{a['p10']:.1f}%**")
        rows["Largest after"].append(f"{top[0]} {top[1]:.1f}%" if top else "n/a")
    heads = [GLANCE_HEADS.get(k, k) for k in results]
    out = ["| | " + " | ".join(heads) + " |", "|---|" + "---|" * len(heads)]
    out += [f"| {k} | " + " | ".join(v) + " |" for k, v in rows.items()]
    return out


def print_report(results: dict[str, dict], holdings: list[dict], universe: list[dict],
                 table: dict | None = None) -> None:  # fmt: skip
    by = {h["ticker"]: h for h in holdings} | {u["ticker"]: u for u in universe}
    print("\n## At a glance (portfolio %; yearly return over 6 years, nominal USD, after tax and fees; "
          "simulated, names correlated)")  # fmt: skip
    print("\n".join(glance_table(results, holdings, universe)))
    print("\n## Holdings (6-year after-tax IRR %, USD; hold = keep the shares, tax on the gain paid in year 6)")
    print("| Symbol | Ticker | Weight | Gain | 15y verdict | Lens | Hold P10/P50/P90 | New money P50 | Rerating base "
          "(drift/none/full) | " + " | ".join(f"Action {k}" for k in results) + " |")  # fmt: skip
    print("|---|---|---|---|---|---|---|---|---|" + "---|" * len(results))
    for h in sorted(holdings, key=lambda h: -h["weight"]):
        rr = h["rerating"]
        acts = " | ".join(f"{r['actions'][h['ticker']][0]} ({r['actions'][h['ticker']][1]})" for r in results.values())
        print(f"| {h['symbol']} | {h['ticker']} | {h['weight']:.1f}% | {h['gain']:.1f}% | {h['verdict']} | {h['lens']} "
              f"| {_f(h['hold']['p10'])} / {_f(h['hold']['p50'])} / {_f(h['hold']['p90'])} | {_f(h['new']['p50'])} "
              f"| {_f(rr['drift'])} / {_f(rr['entry'])} / {_f(rr['exit'])} | {acts} |")  # fmt: skip
    first = next(iter(results.values()))
    print(f"\nPortfolio hold P50 (weighted, invested part): {first['portfolio_p50_hold']:.1f}%")
    due_held = [h for h in holdings if h.get("due") or h.get("unverified")]
    if due_held:
        print("\n## Due (outperform-15y report clock: check in step 3 even on a gain)")
        for h in due_held:
            tags = list(h.get("due") or []) + (["unverified"] if h.get("unverified") else [])
            print(f"- {h['ticker']} ({h['symbol']}): {', '.join(tags)}")
    print("\n## Buy universe (best new-money P50, priced live)")
    print("| Ticker | Name | 15y verdict | New P10/P50/P90 | Price / max buy | Due | Price |")
    print("|---|---|---|---|---|---|---|")
    for u in sorted(universe, key=lambda u: -u["new"]["p50"])[:12]:
        due_s = ", ".join(u.get("due") or []) or "—"
        print(f"| {u['ticker']} | {u['name']} | {u['verdict']} | {_f(u['new']['p10'])} / {_f(u['new']['p50'])} / "
              f"{_f(u['new']['p90'])} | {u['price_to_max']} | {due_s} | {u['price_src']} |")  # fmt: skip
    due_buy = [u for u in universe if u.get("due")]
    if due_buy:
        print("Note: buyable names with pending interim/since-record checks (verify before buying): "
              + ", ".join(f"{u['ticker']} ({'/'.join(u['due'])})" for u in due_buy))  # fmt: skip
    if table:
        print_derisk_table(table)
    for key, res in results.items():
        print_option(OPTIONS.get(key, key), res, by)


def print_option(title: str, res: dict, by: dict) -> None:
    print(f"\n# {title} ({MAX_SELLS} sales, rule 7 filling the rest; at most {MAX_BUYS} buys; "
          f"fee {TRADE_COST_PCT:g}% a side)")  # fmt: skip
    if res.get("derisk_fallback"):
        print("NOTE: a name has no simulation draws, so this option fell back to the return rules (option A's).")
    elif res.get("objective") == "derisk":
        print(f"Chosen on the portfolio's simulated P10 (its P50 never lower; a switch must add {DERISK_BAR_PTS:g} "
              "P10 pts after tax and fees); no appraisal-noise robustness check, since the choice rests on the "
              "simulation, not on the names' P50s.")  # fmt: skip
    print("\n## Trades")
    for t in res["trades"]:
        name = by[t["ticker"]].get("symbol") or by[t["ticker"]].get("name", "")
        print(
            f"- {t['side'].upper()} {t['ticker']} ({name}): {t['weight']:.2f}% of the portfolio"
            + (f", tax {t['tax']:+.2f}%" if t["side"] == "sell" else "")
            + f" [rule {t['rule']}] {t['why']}"
        )
    if not res["trades"]:
        print("- none: no rule fired")
    if res.get("waiting"):
        bound = (f"the {MAX_SELLS}-sale limit is used" if res.get("limit_bound", "sells") == "sells"
                 else f"the {MAX_BUYS}-buy limit is used")  # fmt: skip
        print(f"\n## Waiting for the next review (clear the bar, but {bound})")
        for x in res["waiting"]:
            print(f"- SWITCH {x['ticker']} ({x['weight']:.2f}%): {x['why']}")
    print("\n## Net orders (portfolio %, sells first)")
    for t, v in sorted(res["net"].items(), key=lambda x: x[1]):
        if abs(v) > 0.005:
            print(f"- {'SELL' if v < 0 else 'BUY'} {t}: {abs(v):.2f}%")
    tot_after = sum(res["weights_after"].values()) + res.get("fixed", 0.0) or 1.0
    over = {t: v / tot_after * 100 for t, v in res["weights_after"].items()
            if t != INDEX and v / tot_after * 100 > MAX_WEIGHT + 0.05}
    for t, v in over.items():
        print(f"  WARN {t} ends at {v:.1f}%, above the {MAX_WEIGHT:g}% limit"
              + (": the 2 buys could not take all the money within it" if t in res["net"] and res["net"][t] > 0
                 else ": held above the limit (trim waits for the order limit)"))  # fmt: skip
    print(f"\nTax triggered: {res['tax']:.2f}% of the portfolio. Fees: {res['costs']:.2f}% "
          f"({TRADE_COST_PCT:g}% a side). Cash left: {res['cash_left']:.2f}%.")  # fmt: skip
    b, a = res["before"], res["after"]
    if a.get("method") == "portfolio":
        print(f"6-year after-tax IRR of the portfolio, P10 / P50 / P90 (simulated, names correlated): before "
              f"{b['p10']:.1f}% / {b['p50']:.1f}% / {b['p90']:.1f}%, after {a['p10']:.1f}% / {a['p50']:.1f}% / "
              f"{a['p90']:.1f}%. Weighted P10 of the names (no credit for spreading): before {b['weighted_p10']:.1f}%, "
              f"after {a['weighted_p10']:.1f}%")  # fmt: skip
    else:
        print(f"6-year after-tax IRR, weighted P50 / weighted P10 (no diversification credit): before {b['p50']:.1f}% "
              f"/ {b['p10']:.1f}%, after {a['p50']:.1f}% / {a['p10']:.1f}%")  # fmt: skip
    rb = res.get("robustness")
    if rb:
        print(
            f"\n## Robustness ({rb['draws']} draws, each name's figures moved by noise of sd {rb['noise_pts']:g} pts)"
        )
        for t, v in rb["fires"].items():
            print(f"- SELL {t}: fires in {v:.0%} of draws" + ("  FRAGILE" if t in rb["fragile"] else ""))
        for t, v in rb["noise_only"].items():
            print(f"- (not proposed) {t}: sold in {v:.0%} of draws")
        for b_, x in rb["bars"].items():
            print(f"- at a bar of {b_} pts: {len(x['sells'])} sales ({', '.join(x['sells'])}), tax {x['tax']:.2f}%, "
                  f"portfolio P50 / P10 after {x['after']['p50']:.1f}% / {x['after']['p10']:.1f}%")  # fmt: skip
    print("\n## Weights after")
    tot = sum(res["weights_after"].values()) + res.get("fixed", 0.0)
    for t, v in sorted(res["weights_after"].items(), key=lambda x: -x[1]):
        print(f"- {t}: {v / tot * 100:.1f}%")
    if res.get("fixed"):
        print(f"- held fixed (never traded, no figures): {res['fixed'] / tot * 100:.1f}%")
    for field, c in res["concentration"].items():
        print(f"\n{field.title()} after: " + ", ".join(f"{k} {v / tot * 100:.0f}%" for k, v in c["weights"].items()))
        if c["warn"]:
            print(f"  WARN above the {field} limit: {', '.join(c['warn'])}")


# ---------------------------------------------------------------- main


def _due_info() -> tuple[dict[str, list[str]], set[str]]:
    """Read-only lookup of outperform-15y's report clock (`history.due()`) and unverified (`not-found`) interim checks.
    Returns ({ticker: reasons}, {unverified_ticker_upper}); empty when unavailable (e.g. synthetic tests)."""
    try:
        import history  # outperform-15y's, on the path through horizon

        due_map = {t: list(reasons) for t, _, reasons, _ in history.due()}
        checks = history.load_checks()
        unverified = {
            t.upper() for t, entries in checks.items() if entries and entries[-1].get("status") == "not-found"
        }
        return due_map, unverified
    except Exception:
        return {}, set()


def _fx_currency(ticker: str, financial_currency: str | None, trading_currency: str | None) -> str | None:
    """Normalized reporting currency for FX correlation shocks: prefers `financial_currency` (reveal, else pipeline
    `financialCurrency`), falling back to `trading_currency` with minor units (e.g. `GBp` -> `GBP`) resolved."""
    m = sector_country().get(ticker, {})
    raw = financial_currency or m.get("financialCurrency") or trading_currency
    if not raw or not isinstance(raw, str):
        return None
    raw = raw.strip()
    if not raw:
        return None
    try:
        from fq.fx import MINOR_UNITS

        if raw in MINOR_UNITS:
            return MINOR_UNITS[raw][0]
    except ImportError:
        pass
    return raw.upper()


def _factors(ticker: str, currency: str | None, spread_country: str | None = None,
             financial_currency: str | None = None) -> dict:  # fmt: skip
    """The keyword arguments that place a name on the run's shared factors: its sector, its country group (preferring
    the reveal's `spread_country`, the riskier of HQ and reporting economy) and its reporting currency (normalized,
    so HK-listed CNY earners correlate on CNY and `GBp` maps to `GBP`)."""
    m = sector_country().get(ticker, {})
    country = spread_country or m.get("country")
    return {
        "key": ticker,
        "sector": m.get("sector"),
        "country": country_group(country) if country else None,
        "currency": _fx_currency(ticker, financial_currency, currency),
    }


def derisk_candidates(universe: list[dict], index_p50: float) -> list[dict]:
    """Option C buy universe: all OUTPERFORM CANDIDATEs, plus any WATCH name close to candidate
    (`price_to_max <= DERISK_WATCH_MAX_RATIO`) that also clears the index hurdle (`_adj_p50 >= index_p50 + INDEX_MARGIN_PTS`)."""
    out = []
    for u in universe:
        if u["ticker"] == INDEX:
            continue
        v = u.get("verdict")
        if v == "OUTPERFORM CANDIDATE":
            out.append(u)
        elif v == "WATCH":
            try:
                ratio = float(u.get("price_to_max"))
            except (TypeError, ValueError):
                ratio = math.inf
            if ratio <= DERISK_WATCH_MAX_RATIO and _adj_p50(u) >= index_p50 + INDEX_MARGIN_PTS:
                out.append(u)
    return out


def build_index(shocks: horizon.Shocks | None = None, gain: float = 0.0) -> dict:
    """The index fund as a name (`horizon.index_view`, price 1.0): not an appraisal, so no winner's-curse shift, no
    impairment and never stale."""
    view = horizon.index_view()
    x = horizon.assess(view, 1.0, gain, shocks=shocks, key=INDEX, currency="USD", market=True)
    g = x["lenses"][x["governing"]]
    sp = json.loads(horizon.SP500.read_text(encoding="utf-8"))
    return {"ticker": INDEX, "name": "Index fund (the 15-year skill's S&P 500, taxed as a fund)",
            "verdict": "INDEX", "price": 1.0, "price_src": f"sp500.json {sp.get('as_of')}", "price_to_max": None,
            "lens": x["governing"], "shrink_pts": 0.0, "spread": 0.0, "spread_country": "United States", "gain": gain,
            "draws_hold": x["draws_hold"], "draws_new": x["draws_new"], "hold": x["hold"], "new": x["new"],
            "hold_raw": x["hold"], "new_raw": x["new"], "hold_cases": g["hold_cases"], "rerating": g["base_rerating"],
            "new_rerating": g["new_rerating"], "entry_multiple": g["entry_multiple"], "impaired": [], "gate_notes": {},
            "appraised_days_ago": 0, "stale": False, "due": [], "unverified": False, "pending": None, "memo": None}  # fmt: skip


def build_holding(row: dict, ticker: str, hist: dict, offline: bool, today: datetime, stale: set[str],
                  shocks: horizon.Shocks | None = None, due_map: dict[str, list[str]] | None = None,
                  unverified: set[str] | None = None) -> dict:  # fmt: skip
    if ticker == INDEX:
        return {**build_index(shocks, row["gain"]), **row, "ticker": INDEX}
    loaded = load(ticker)
    if loaded is None:
        sys.exit(f"{row['symbol']} -> {ticker}: no outperform-15y appraisal and reveal; appraise it first.")
    app, rev = loaded
    price, src = price_of(ticker, rev, offline)
    x = horizon.assess(app, price, row["gain"], shocks=shocks,
                       **_factors(ticker, rev.get("currency"), rev.get("spread_country"),
                                  rev.get("financial_currency")))  # fmt: skip
    gov = x["lenses"][x["governing"]]
    h = hist.get(ticker, {})
    d = shrink_pts(rev, x["governing"])
    return {**row, "ticker": ticker, "price": price, "price_src": src, "lens": x["governing"], "shrink_pts": d,
            "spread": float(rev.get("sovereign_spread_pct") or 0.0), "spread_country": rev.get("spread_country"),
            "us_inflation_pct": app.get("us_inflation_pct"),
            "draws_hold": x["draws_hold"] + d, "draws_new": x["draws_new"] + d,
            "hold": _shift(x["hold"], d), "new": _shift(x["new"], d), "hold_raw": x["hold"], "hold_cases": gov["hold_cases"],
            "rerating": _shift(gov["base_rerating"], d), "new_rerating": _shift(gov["new_rerating"], d),
            "entry_multiple": gov["entry_multiple"], "verdict": h.get("verdict") or rev.get("verdict"),
            "price_to_max": h.get("price_to_max"), "memo": h.get("memo_file"),
            "impaired": impaired(app), "gate_notes": {k: (app.get("gate_notes") or {}).get(k) for k in ("forensic", "business")},
            "appraised_days_ago": age_days(app, today),
            "due": (due_map or {}).get(ticker, []), "unverified": ticker.upper() in (unverified or set()),
            "stale": ticker in stale or age_days(app, today) > STALE_DAYS}  # fmt: skip


def build_universe(held: set[str], hist: dict, offline: bool, today: datetime, live_top: int,
                   shocks: horizon.Shocks | None = None, due_map: dict[str, list[str]] | None = None,
                   unverified: set[str] | None = None) -> list[dict]:  # fmt: skip
    """Buyable names from outperform-15y: always includes every OUTPERFORM CANDIDATE (so Option C and the derisk table
    see every diversifying candidate), plus the best WATCH names up to `live_top`, pre-ranked by shrunk,
    spread-adjusted 6-year base IRR. Skips candidates that are unverified (`not-found`) or due a new annual report."""
    due_map = due_map or {}
    unverified = unverified or set()
    pre_oc, pre_watch, skipped = [], [], []
    for t, r in hist.items():
        if (t in held or r.get("verdict") not in BUYABLE or str(r.get("split_suspected")) == "True"
                or ungraded(r)):  # fmt: skip
            continue
        reasons = due_map.get(t, [])
        if t.upper() in unverified or any(k in reasons for k in ("new-report", "overdue")):
            skipped.append(t)
            continue
        loaded = load(t)
        if loaded is None or impaired(loaded[0]) or age_days(loaded[0], today) > STALE_DAYS:
            continue
        app, rev = loaded
        try:
            lens_bases = {k: horizon.case_irr_h(horizon.returns.lens(app, k), "base", float(rev["price_usd"]))
                          for k in horizon.returns.governing(app) if horizon.returns.lens(app, k)}  # fmt: skip
            if not lens_bases:
                continue
            gov = min(lens_bases, key=lens_bases.get)
            score = lens_bases[gov] + shrink_pts(rev, gov) - float(rev.get("sovereign_spread_pct") or 0.0)
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        if math.isfinite(score):
            bucket = pre_oc if r.get("verdict") == "OUTPERFORM CANDIDATE" else pre_watch
            bucket.append((score, t, app, rev, r))
    if skipped:
        print(f"Skipped buyable names due/unverified in outperform-15y: {', '.join(sorted(skipped))}")
    pre_oc.sort(key=lambda x: -x[0])
    pre_watch.sort(key=lambda x: -x[0])
    picked = pre_oc + pre_watch[: max(0, live_top - len(pre_oc))]
    out = []
    for _, t, app, rev, r in picked:
        price, src = price_of(t, rev, offline)
        x = horizon.assess(app, price, 0.0, shocks=shocks,
                           **_factors(t, rev.get("currency"), rev.get("spread_country"),
                                      rev.get("financial_currency")))  # fmt: skip
        d = shrink_pts(rev, x["governing"])
        out.append({"ticker": t, "name": r.get("name", ""), "gain": 0.0, "verdict": r.get("verdict"),
                    "spread": float(rev.get("sovereign_spread_pct") or 0.0), "spread_country": rev.get("spread_country"),
                    "us_inflation_pct": app.get("us_inflation_pct"),
                    "due": due_map.get(t, []), "unverified": False,
                    "draws_new": x["draws_new"] + d, "draws_hold": x["draws_new"] + d,
                    "price": price, "price_src": src, "price_to_max": r.get("price_to_max"), "lens": x["governing"],
                    "shrink_pts": d, "new": _shift(x["new"], d),
                    "new_rerating": _shift(x["lenses"][x["governing"]]["new_rerating"], d), "hold": _shift(x["new"], d), "new_raw": x["new"],
                    "pending": r.get("pending"), "memo": r.get("memo_file")})  # fmt: skip
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input")
    ap.add_argument("--offline", action="store_true", help="use the reveals' stored prices")
    ap.add_argument("--live-top", type=int, default=LIVE_TOP)
    ap.add_argument("--stale", nargs="*", default=[], help="pipeline tickers to treat as stale (newer report)")
    ap.add_argument("--no-ledger", action="store_true")
    ap.add_argument("--fixed", nargs="*", default=[], help="input symbols held but never traded nor appraised (e.g. a "
                    "coin): they count in the whole portfolio's weights and limits; the return figures leave them out")
    ap.add_argument("--tag", default="", help="a label for another person's portfolio: its own advice file and "
                    "ticker map (<date>_<tag>_advice.json, tickers_<tag>.json)")
    a = ap.parse_args()

    if not horizon.LOCAL_SETTINGS.is_file():
        sys.exit(
            f"No {horizon.LOCAL_SETTINGS.name} in the skill's folder: write your tax rates there first, "
            '{"tax_pct": <tax on dividends and gains>, "wht_credit_max": <withholding credited>} (gitignored).'
        )
    today = datetime.now()
    global TICKERS
    if a.tag:
        TICKERS = OUT / f"tickers_{a.tag}.json"
    rows, cash = read_input(Path(a.input))
    keep = {s.upper() for s in a.fixed}
    fixed = sum(r["weight"] for r in rows if r["symbol"].upper() in keep)
    rows = [r for r in rows if r["symbol"].upper() not in keep]
    total = sum(r["weight"] for r in rows) + cash + fixed
    if abs(total - 100) > 1.0:
        print(f"Note: weights sum to {total:.1f}%; they are rescaled to 100.")
        for r in rows:
            r["weight"] *= 100 / total
        cash *= 100 / total
        fixed *= 100 / total
    if fixed:
        print(f"Held fixed (never traded; out of the return figures): {', '.join(sorted(keep))}, {fixed:.1f}% of the portfolio")
    hist = history_rows()
    cache, unresolved = resolve_all(rows, known_tickers())
    OUT.mkdir(parents=True, exist_ok=True)
    TICKERS.write_text(json.dumps(cache, indent=1, sort_keys=True), encoding="utf-8")
    if unresolved:
        for s, hits in unresolved.items():
            print(f"UNRESOLVED {s}: candidates {hits or 'none'}; add it to {TICKERS.relative_to(ROOT)}")
        sys.exit(2)
    print("Tickers: " + ", ".join(f"{r['symbol']}->{cache[r['symbol']]}" for r in rows))

    stale = set(a.stale)
    shocks = horizon.Shocks(horizon.SIM_N, seed=0)  # one set of shared factors for every name in the run
    due_map, unverified = _due_info()
    holdings = [build_holding(r, cache[r["symbol"]], hist, a.offline, today, stale, shocks, due_map, unverified)
                for r in rows]  # fmt: skip
    universe = build_universe({h["ticker"] for h in holdings}, hist, a.offline, today, a.live_top, shocks,
                              due_map, unverified)  # fmt: skip
    if INDEX not in {h["ticker"] for h in holdings}:
        universe.append(build_index(shocks))  # option A's default: what a single name must beat
    meta = {k: dict(v) for k, v in sector_country().items()}
    for x in holdings + universe:
        if x.get("spread_country"):
            meta.setdefault(x["ticker"], {})["country"] = x["spread_country"]
    results = {}
    idx_p50 = next((u["new"]["p50"] for u in holdings + universe if u["ticker"] == INDEX), -math.inf)
    names = derisk_candidates(universe, idx_p50)  # option C: OCs + close, index-beating WATCHes
    for key, uni, objective in (("full", universe, "return"), ("held", [], "return"), ("derisk", names, "derisk")):
        res = decide(holdings, cash, uni, meta, fixed=fixed, objective=objective)
        res["concentration"] = concentration(res["weights_after"], meta)
        res["concentration_before"] = concentration({h["ticker"]: h["weight"] for h in holdings}, meta)
        # option C rests on the simulation, not on the names' P50s: the appraisal-noise check does not apply
        res["robustness"] = robustness(holdings, cash, uni, meta, res, fixed=fixed) if objective == "return" else None
        results[key] = res
    table = derisk_table(holdings, cash, universe, meta, fixed)
    print_report(results, holdings, universe, table)

    stamp = today.strftime("%Y-%m-%d")
    record = {"run_at": today.isoformat(timespec="seconds"), "input": str(a.input), "cash": cash, "fixed": fixed, "tag": a.tag,
              "settings": {"tax": horizon.TAX_PCT, "wht_credit_max": horizon.WHT_CREDIT_MAX,
                           "switch_bar": SWITCH_BAR_PTS, "max_weight": MAX_WEIGHT, "min_weight": MIN_WEIGHT,
                           "tie_band": TIE_BAND_PTS, "flat_bar": FLAT_BAR_PTS, "port_p10_tol": PORT_P10_TOL, "trade_cost": TRADE_COST_PCT,
                           "min_trade": MIN_TRADE_PCT, "sector_cap": SECTOR_CAP, "country_cap": COUNTRY_CAP,
                           "max_sells": MAX_SELLS, "max_buys": MAX_BUYS, "index_margin": INDEX_MARGIN_PTS,
                           "fund_tax": horizon.FUND_TAX_PCT, "fund_ter": horizon.FUND_TER_PCT,
                           "derisk_step": DERISK_STEP, "derisk_bar": DERISK_BAR_PTS,
                           "derisk_watch_max_ratio": DERISK_WATCH_MAX_RATIO,
                           "years": horizon.YEARS, "offline": a.offline},
              "holdings": [_no_draws(h) for h in holdings], "universe": [_no_draws(u) for u in universe],
              "derisk_table": table,
              "results": {k: {**r, "actions": {t: list(v) for t, v in r["actions"].items()}}
                          for k, r in results.items()}}  # fmt: skip
    path = OUT / f"{stamp}{'_' + a.tag if a.tag else ''}_advice.json"
    path.write_text(json.dumps(_finite(record), indent=1, default=str), encoding="utf-8")
    print(f"\nSaved {path.relative_to(ROOT)}")
    if not a.no_ledger:
        options = {k: {"actions": record["results"][k]["actions"], "trades": r["trades"], "net": r["net"],
                       "waiting": r["waiting"],
                       "tax": r["tax"], "costs": r["costs"], "robustness": r["robustness"],
                       "before": r["before"], "after": r["after"]} for k, r in results.items()}  # fmt: skip
        with open(OUT / (f"ledger_{a.tag}.jsonl" if a.tag else "ledger.jsonl"), "a", encoding="utf-8") as f:
            f.write(json.dumps(_finite({"run_at": record["run_at"], "settings": record["settings"],
                                        "options": options,
                                        "hold_p50": {h["ticker"]: h["hold"]["p50"] for h in holdings}}),
                               default=str) + "\n")  # fmt: skip


def _no_draws(x: dict) -> dict:
    """A name without its simulation draws (thousands of numbers each), for the saved JSON."""
    return {k: v for k, v in x.items() if not k.startswith("draws_")}


def _finite(v):
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: _finite(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_finite(x) for x in v]
    return v


if __name__ == "__main__":
    main()
