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
At most `MAX_SELLS` sales and `MAX_BUYS` buys per review. A buy never takes a sector or country above its cap;
holdings already above are reported, not sold. Two options are run: A on the full universe, B adding only to
existing positions. Net buys below
`MIN_TRADE_PCT` are folded into the largest buy. `robustness()` reruns the rules on noisy figures (report only).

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
PIPELINE_CSVS = [ROOT / "output" / s / "full_analysis.csv" for s in ("benchmark", "portfolio")]

SWITCH_BAR_PTS = 3.0  # after-tax P50 points a year a switch must add (user, Dec 13, 2026)
MAX_WEIGHT = 12.0  # % of the portfolio: trim above (user, Dec 13, 2026)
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
MAX_SELLS = 2  # at most this many sales (and trims) per review (user, Dec 13, 2026)
MAX_BUYS = 2  # at most this many names bought or added to per review (user, Dec 13, 2026)
MIN_TRADE_PCT = 0.5  # %: no net buy below this
NOISE_PTS = 1.5  # appraisal noise, sd of a shift to each name's figures, for the robustness check
NOISE_DRAWS = 200
FRAGILE = 0.7  # a sale that fires in fewer draws than this is fragile
BUYABLE = ("OUTPERFORM CANDIDATE", "WATCH")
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
    """Pipeline ticker -> name, from the outperform-15y history and the pipeline's tables."""
    out: dict[str, str] = {}
    for p in PIPELINE_CSVS:
        if p.is_file():
            import pandas as pd

            df = pd.read_csv(p, usecols=["Ticker", "shortName"])
            out.update({str(t): str(n) for t, n in zip(df["Ticker"], df["shortName"], strict=False)})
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
    return json.loads(a.read_text(encoding="utf-8")), json.loads(r.read_text(encoding="utf-8"))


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


def allocate(amount: float, targets: list[dict], room: dict[str, float], held: dict[str, float],
             meta: dict[str, dict] | None = None, chosen: set[str] | None = None,
             max_names: int | None = None, fixed: float = 0.0) -> tuple[list[tuple], float]:  # fmt: skip
    """Water-filling: the names whose new-money P50 is within `TIE_BAND_PTS` of the best still open share the money
    in rounds of `ALLOC_STEP`; as they fill, the next names join. Each name up to its room and to what its country
    and sector caps leave (a buy never takes a group above its cap; a group already above it gets no buys); a name not
    yet held takes at least MIN_WEIGHT. With `max_names`, the money goes to the names in `chosen` (already bought in
    this review) and to at most `max_names - len(chosen)` others. Returns ([(ticker, amount)], what could not be
    placed), leaving `room` and `held` untouched. `targets` are in order of preference (`rank`)."""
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
        lim = min(room.get(x, 0.0), MAX_WEIGHT * scale - held.get(x, 0.0)) - out.get(x, 0.0)
        return min([lim] + [cap * scale - gw.get((f, g), 0.0) for f, g, cap in keys])

    while left > EPS and open_:
        if free <= 0:
            open_ = [t for t in open_ if t["ticker"] in chosen or t["ticker"] in out]
            if not open_:
                break
        top = max(t["new"]["p50"] for t in open_)
        for t in [t for t in open_ if t["new"]["p50"] >= top - TIE_BAND_PTS]:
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
            take = min(room.get(x, 0.0), MAX_WEIGHT * scale - held.get(x, 0.0)) - out.get(x, 0.0)
            take = min(take, left)
            if take > EPS and held.get(x, 0.0) > EPS:
                if x not in chosen and x not in out:
                    free -= 1
                out[x] = out.get(x, 0.0) + take
                left -= take
    return list(out.items()), max(left, 0.0)


def rank(names: list[dict]) -> list[dict]:
    """Order of preference for new money: the names within `TIE_BAND_PTS` of the best P50 first, by their P10 (with
    two buys at most, a tie the appraisals cannot split is decided on the bear case), then the rest by P50."""
    if not names:
        return []
    top = max(x["new"]["p50"] for x in names)
    band = sorted((x for x in names if x["new"]["p50"] >= top - TIE_BAND_PTS), key=lambda x: -x["new"]["p10"])
    rest = sorted((x for x in names if x["new"]["p50"] < top - TIE_BAND_PTS), key=lambda x: -x["new"]["p50"])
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
) -> dict:
    """Apply the rules. `holdings`: dicts with ticker, weight, gain, hold/new (P10/P50/P90), impaired, stale.
    `universe`: buyable names not held, with new (P10/P50/P90); empty = only add to holdings (option B).
    `bar`: the switch bar (default SWITCH_BAR_PTS). At most MAX_SELLS sales (impaired first, then trims, then the
    switches worth most: weight x edge) and MAX_BUYS names bought. Returns actions, trades, net orders, the weights
    after, tax and trading costs. The money to buy with is net of the trading cost of both sides (`pool`), so the
    weights after sum to 100 less tax and costs."""
    bar = SWITCH_BAR_PTS if bar is None else bar
    c = TRADE_COST_PCT / 100
    by = {h["ticker"]: h for h in holdings} | {u["ticker"]: u for u in universe}
    w = {h["ticker"]: h["weight"] for h in holdings}
    pool, tax, actions, trades = cash * (1 - c), 0.0, {}, []
    costs = cash * c

    def sell(t: str, amount: float, rule: str, why: str) -> None:
        nonlocal pool, tax, costs
        tx = horizon.tax_on_sale(amount, by[t]["gain"])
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
        if t not in frozen and w[t] > MAX_WEIGHT + EPS:
            if n_sells < MAX_SELLS:
                sell(t, w[t] - MAX_WEIGHT, "3 size limit", f"above {MAX_WEIGHT:g}%")
                actions[t] = ("TRIM", "3 size limit")
                n_sells += 1
            else:
                actions[t] = ("TRIM next review", "3 size limit; order limit")

    live = [h for h in holdings if h["ticker"] not in frozen and w[h["ticker"]] > EPS]
    tot = sum(w[h["ticker"]] for h in live) or 1.0
    port_p50 = sum(w[h["ticker"]] * h["hold"]["p50"] for h in live) / tot
    room = {h["ticker"]: max(0.0, MAX_WEIGHT - w[h["ticker"]]) for h in live} | {
        u["ticker"]: MAX_WEIGHT for u in universe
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

    def targets(exclude: set[str]) -> list[dict]:
        return rank([by[t] for t in room if t not in exclude and room[t] > EPS])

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

    if pool > EPS:
        place(pool, "5 fully invested", "cash and proceeds to the best 6-year after-tax P50", sold)

    def port_p10(kept: dict[str, float], bought: dict[str, float]) -> float | None:
        q = _portfolio_q(kept, bought, by, pool, 100 - fixed)
        return q["p10"] if q else None

    def switches(chosen: set[str], fresh: bool = False) -> list[tuple]:
        """The switches that clear the bar, worth most first: (worth, adv, holding, plan, p50, p10, flat, port).
        `port`: the portfolio's simulated P10 (before, after), or None without draws. `fresh`: as at the next review:
        new buy slots, into names not already bought in this review."""
        out = []
        before = port_p10(w, buys)
        for h in live:
            t = h["ticker"]
            if t in sold or t in buys or w[t] <= EPS:
                continue
            tg = targets(sold | {t})
            if fresh:
                tg = [x for x in tg if x["ticker"] not in buys]
            if not tg:
                continue
            amount = (w[t] - horizon.tax_on_sale(w[t], h["gain"]) - w[t] * c) * (1 - c)
            held = {x: w.get(x, 0.0) + buys.get(x, 0.0) for x in by}
            plan, left = allocate(amount, tg, room, held, meta, chosen, MAX_BUYS, fixed)
            if left > EPS or not plan:  # a switch needs somewhere to put all the money within the limits
                continue
            sw = functools.partial(horizon.switch_irr, gain_old_pct=h["gain"], cost_pct=TRADE_COST_PCT)
            p50, p10 = sw(_blend(plan, by, "p50")), sw(_blend(plan, by, "p10"))
            adv = p50 - h["hold"]["p50"]
            # robust to timing: with no multiple moving at all in 6 years, the switch must still gain FLAT_BAR_PTS
            flat = sw(_blend(plan, by, "entry", "new_rerating")) - h["rerating"]["entry"]
            if not (adv >= bar and p10 >= h["hold"]["p10"] and flat >= FLAT_BAR_PTS):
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
                    if after < before - PORT_P10_TOL:
                        continue
                    port = (before, after)
            out.append((adv * w[t], adv, h, plan, p50, p10, flat, port))  # worth: the edge times the money moved
        return sorted(out, key=lambda x: -x[0])

    def why_of(adv, h, plan, p50, p10, flat, port) -> str:
        names = [x for x, _ in sorted(plan, key=lambda p: -p[1])]
        pp = f"; portfolio P10 {port[0]:.1f}% -> {port[1]:.1f}%" if port else ""
        return (f"after-tax 6y P50 {h['hold']['p50']:.1f}% -> {p50:.1f}% (+{adv:.1f} pts), "
                f"P10 {h['hold']['p10']:.1f}% -> {p10:.1f}%; with no rerating {flat:+.1f} pts{pp}; into "
                f"{', '.join(names)}")  # fmt: skip

    # 6. switches: the one worth most, one at a time, while one clears the bar and the sale limit allows
    while n_sells < MAX_SELLS:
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
    # what the sale limit holds back: switches that clear the bar on their own (fresh buys), for the next review
    waiting = []
    for _, adv, h, plan, p50, p10, flat, port in switches(set(), fresh=True):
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
            "waiting": waiting,
            "cash_left": max(pool, 0.0),
            "portfolio_p50_hold": port_p50,
            "fixed": fixed,
            "before": _wealth_rate({h["ticker"]: h["weight"] for h in holdings}, {}, by, cash, base=100 - fixed),
            "after": _wealth_rate(w, buys, by, 0.0, pool, base=100 - fixed)}  # fmt: skip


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
    sells = {t["ticker"] for t in res["trades"] if t["side"] == "sell"}
    count: dict[str, int] = {}
    for _ in range(draws):
        hs, us = [dict(x) for x in holdings], [dict(x) for x in universe]  # each moved field is replaced, not edited
        for x in hs + us:
            e = rng.gauss(0, sd)
            for f in ("hold", "new", "rerating", "new_rerating"):
                if x.get(f):
                    x[f] = {k: v + e for k, v in x[f].items()}
            for f in ("draws_hold", "draws_new"):
                if x.get(f) is not None:
                    x[f] = x[f] + e
        r = decide(hs, cash, us, meta, fixed=fixed)
        for t in {t["ticker"] for t in r["trades"] if t["side"] == "sell"}:
            count[t] = count.get(t, 0) + 1
    fires = {t: count.get(t, 0) / draws for t in sorted(sells, key=lambda t: -count.get(t, 0))}
    bars = {}
    for b in (SWITCH_BAR_PTS + 1, SWITCH_BAR_PTS + 2):
        r = decide(holdings, cash, universe, meta, bar=b, fixed=fixed)
        bars[f"{b:g}"] = {"sells": sorted({t["ticker"] for t in r["trades"] if t["side"] == "sell"}),
                          "tax": r["tax"], "after": r["after"]}  # fmt: skip
    return {"noise_pts": sd, "draws": draws, "fires": fires,
            "fragile": [t for t, v in fires.items() if v < FRAGILE],
            "noise_only": {t: n / draws for t, n in count.items() if t not in sells and n / draws >= 0.25},
            "bars": bars}  # fmt: skip


# ---------------------------------------------------------------- report


def concentration(weights: dict[str, float]) -> dict:
    meta = sector_country()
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


OPTIONS = {"full": "Option A: buys from the full universe", "held": "Option B: only add to existing positions"}


def print_report(results: dict[str, dict], holdings: list[dict], universe: list[dict]) -> None:
    by = {h["ticker"]: h for h in holdings} | {u["ticker"]: u for u in universe}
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
    print("\n## Buy universe (best new-money P50, priced live)")
    print("| Ticker | Name | 15y verdict | New P10/P50/P90 | Price / max buy | Price |")
    print("|---|---|---|---|---|---|")
    for u in sorted(universe, key=lambda u: -u["new"]["p50"])[:12]:
        print(f"| {u['ticker']} | {u['name']} | {u['verdict']} | {_f(u['new']['p10'])} / {_f(u['new']['p50'])} / "
              f"{_f(u['new']['p90'])} | {u['price_to_max']} | {u['price_src']} |")  # fmt: skip
    for key, res in results.items():
        print_option(OPTIONS.get(key, key), res, by)


def print_option(title: str, res: dict, by: dict) -> None:
    print(f"\n# {title} (at most {MAX_SELLS} sales and {MAX_BUYS} buys; fee {TRADE_COST_PCT:g}% a side)")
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
        print(f"\n## Waiting for the next review (clear the bar, but the {MAX_SELLS}-sale limit is used)")
        for x in res["waiting"]:
            print(f"- SWITCH {x['ticker']} ({x['weight']:.2f}%): {x['why']}")
    print("\n## Net orders (portfolio %, sells first)")
    for t, v in sorted(res["net"].items(), key=lambda x: x[1]):
        if abs(v) > 0.005:
            print(f"- {'SELL' if v < 0 else 'BUY'} {t}: {abs(v):.2f}%")
    tot_after = sum(res["weights_after"].values()) + res.get("fixed", 0.0) or 1.0
    over = {t: v / tot_after * 100 for t, v in res["weights_after"].items() if v / tot_after * 100 > MAX_WEIGHT + 0.05}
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


def _factors(ticker: str, currency: str | None) -> dict:
    """The keyword arguments that place a name on the run's shared factors: its sector, its country group and its
    trading currency (the reveal's)."""
    m = sector_country().get(ticker, {})
    return {
        "key": ticker,
        "sector": m.get("sector"),
        "country": country_group(m["country"]) if m.get("country") else None,
        "currency": currency,
    }


def build_holding(row: dict, ticker: str, hist: dict, offline: bool, today: datetime, stale: set[str],
                  shocks: horizon.Shocks | None = None) -> dict:  # fmt: skip
    loaded = load(ticker)
    if loaded is None:
        sys.exit(f"{row['symbol']} -> {ticker}: no outperform-15y appraisal and reveal; appraise it first.")
    app, rev = loaded
    price, src = price_of(ticker, rev, offline)
    x = horizon.assess(app, price, row["gain"], shocks=shocks, **_factors(ticker, rev.get("currency")))
    gov = x["lenses"][x["governing"]]
    h = hist.get(ticker, {})
    d = shrink_pts(rev, x["governing"])
    return {**row, "ticker": ticker, "price": price, "price_src": src, "lens": x["governing"], "shrink_pts": d,
            "draws_hold": x["draws_hold"] + d, "draws_new": x["draws_new"] + d,
            "hold": _shift(x["hold"], d), "new": _shift(x["new"], d), "hold_raw": x["hold"], "hold_cases": gov["hold_cases"],
            "rerating": _shift(gov["base_rerating"], d), "new_rerating": _shift(gov["new_rerating"], d),
            "entry_multiple": gov["entry_multiple"], "verdict": h.get("verdict") or rev.get("verdict"),
            "price_to_max": h.get("price_to_max"), "memo": h.get("memo_file"),
            "impaired": impaired(app), "gate_notes": {k: (app.get("gate_notes") or {}).get(k) for k in ("forensic", "business")},
            "appraised_days_ago": age_days(app, today),
            "stale": ticker in stale or age_days(app, today) > STALE_DAYS}  # fmt: skip


def build_universe(held: set[str], hist: dict, offline: bool, today: datetime, live_top: int,
                   shocks: horizon.Shocks | None = None) -> list[dict]:  # fmt: skip
    pre = []
    for t, r in hist.items():
        if (t in held or r.get("verdict") not in BUYABLE or str(r.get("split_suspected")) == "True"
                or ungraded(r)):  # fmt: skip
            continue
        loaded = load(t)
        if loaded is None or impaired(loaded[0]) or age_days(loaded[0], today) > STALE_DAYS:
            continue
        app, rev = loaded
        try:
            base = min(horizon.case_irr_h(horizon.returns.lens(app, k), "base", float(rev["price_usd"]))
                       for k in horizon.returns.governing(app) if horizon.returns.lens(app, k))  # fmt: skip
        except (KeyError, TypeError, ValueError, ZeroDivisionError):
            continue
        if math.isfinite(base):
            pre.append((base, t, app, rev, r))
    pre.sort(key=lambda x: -x[0])
    out = []
    for _, t, app, rev, r in pre[:live_top]:
        price, src = price_of(t, rev, offline)
        x = horizon.assess(app, price, 0.0, shocks=shocks, **_factors(t, rev.get("currency")))
        d = shrink_pts(rev, x["governing"])
        out.append({"ticker": t, "name": r.get("name", ""), "gain": 0.0, "verdict": r.get("verdict"),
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
    holdings = [build_holding(r, cache[r["symbol"]], hist, a.offline, today, stale, shocks) for r in rows]
    universe = build_universe({h["ticker"] for h in holdings}, hist, a.offline, today, a.live_top, shocks)
    meta = sector_country()
    results = {}
    for key, uni in (("full", universe), ("held", [])):
        res = decide(holdings, cash, uni, meta, fixed=fixed)
        res["concentration"] = concentration(res["weights_after"])
        res["concentration_before"] = concentration({h["ticker"]: h["weight"] for h in holdings})
        res["robustness"] = robustness(holdings, cash, uni, meta, res, fixed=fixed)
        results[key] = res
    print_report(results, holdings, universe)

    stamp = today.strftime("%Y-%m-%d")
    record = {"run_at": today.isoformat(timespec="seconds"), "input": str(a.input), "cash": cash, "fixed": fixed, "tag": a.tag,
              "settings": {"tax": horizon.TAX_PCT, "wht_credit_max": horizon.WHT_CREDIT_MAX,
                           "switch_bar": SWITCH_BAR_PTS, "max_weight": MAX_WEIGHT, "min_weight": MIN_WEIGHT,
                           "tie_band": TIE_BAND_PTS, "flat_bar": FLAT_BAR_PTS, "port_p10_tol": PORT_P10_TOL, "trade_cost": TRADE_COST_PCT,
                           "min_trade": MIN_TRADE_PCT, "sector_cap": SECTOR_CAP, "country_cap": COUNTRY_CAP,
                           "max_sells": MAX_SELLS, "max_buys": MAX_BUYS,
                           "years": horizon.YEARS, "offline": a.offline},
              "holdings": [_no_draws(h) for h in holdings], "universe": [_no_draws(u) for u in universe],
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
