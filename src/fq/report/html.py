"""Static HTML site: index with quadrant + rankings, one interactive page per company.

Which companies each highlight tab shows is decided in `report.highlights`; this module only renders them."""

import hashlib
import json
import logging
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from fq import forward as fw
from fq import grading, intrinsic
from fq.report import agent_picks as ap
from fq.report import dividend_record, index_charts, value_line
from fq.report import screens as sc
from fq.report.cards import check_pill, grade_pill
from fq.report.company_page import STATIC_FILES, TEMPLATE_DIR, _env, write_company_pages
from fq.report.format import benchmark_note, fmt, headers, period_range, report_periods, summary_columns, summary_rows
from fq.report.highlights import (
    DEEP_MIN_MGMT,
    GROUPS,
    MIN_ALL_PASS,
    SHORTLIST,
    TABS,
    THE_LIST_CASH_MGMT,
    THE_LIST_MIN_GRADE,
    THE_LIST_MIN_SCORE,
    THE_LIST_N,
    THE_LIST_SOURCES,
    Highlights,
    Tab,
    fails,
)
from fq.report.highlights import label as list_label
from fq.report.links import slug
from fq.report.pills import WHT0_LABEL
from fq.settings import Settings
from fq.universe import _read_lines, sovereign_spread

log = logging.getLogger(__name__)

# Left out of the combined ranking table: the row order is the combined rank, and the scores beside it say the rest.
HIDDEN_IN_RANKING = {"Value_Rank_Bench", "Quality_Rank_Bench"}


RANKING_REST = "ranking-rest.js"
_REST_OPEN = '<script type="text/html" id="ranking-rest">'


def _write_index(index: str, out_dir: Path) -> None:
    """Write index.html with the full ranking's lazy rows in their own file (`RANKING_REST`), so the front page does
    not carry ~6 MB nobody reads until a search, filter, sort or "Show all" (`main.js` `ensureAllRows` loads it as a
    script, which works from a local file too). The `?v=` hash keeps a cached copy from meeting another day's page."""
    rest_path = out_dir / RANKING_REST
    start = index.find(_REST_OPEN)
    if start < 0:
        rest_path.unlink(missing_ok=True)
    else:
        end = index.index("</script>", start)
        rows = index[start + len(_REST_OPEN) : end]
        script = f"window.FQ_RANKING_REST = {json.dumps(rows, ensure_ascii=False)};\n"
        rest_path.write_text(script, encoding="utf-8")
        version = hashlib.sha256(script.encode("utf-8")).hexdigest()[:10]
        stub = f'<script type="text/html" id="ranking-rest" data-src="{RANKING_REST}?v={version}">'
        index = index[:start] + stub + index[end:]
    (out_dir / "index.html").write_text(index, encoding="utf-8")


# Full-ranking rows built into the page's table; the rest wait as inert text until a search, filter, sort or
# "Show all" needs them (`main.js` `ensureAllRows`): ~6 MB of rows made phones parse for seconds.
RANKING_EAGER_ROWS = 200

# The one sentence shown under the Highlights heading; `TOP_LIST_NOTE` follows it in a fold.
TOP_LIST_LEAD = (
    f"Every list requires at least {sc.RECORD_MIN_YEARS} annual reports and {sc.LISTED_MIN_YEARS} years listed, "
    "clean accounting, and an AI check of moat, management and the numbers (written by an AI model (Gemini)); "
    "companies that fall short on the AI checks are folded below each table. Agent's 15-year picks are appraised on "
    "their own, by a different AI (Claude), show every name in one table and skip the trading-volume and record floors."
)
# Under the Highlights heading, once for every list (`ranking.trusted`).
TOP_LIST_NOTE = ("Scores are percentiles (0 to 100). Every list leaves out suspect figures, peak-cycle margins, "
                 "distressed balance sheets, collapsing earnings, declining revenue, earnings far ahead of cash, "
                 "shares trading under {liquid} a day, companies with fewer than {record_years} annual reports or "
                 "under {listed_years} years of share or dividend history (a new issue's seller picks the date and "
                 "the figures), business models still to confirm, and the industries AI substitutes or disrupts "
                 "(software, IT services, consulting, staffing, advertising, publishing, education, business services, "
                 "internet content, gaming, health information, entertainment and broadcasting). The rankings hold "
                 "profitable operating companies only; banks, insurers, REITs and utilities are judged against their "
                 "own kind in the By kind lists, holdings in Compounding below NAV. Cheap and good, Cheapest and Best "
                 "businesses are score rankings; the two named cheap also ask an owner yield on the share price above "
                 "the higher of {cheap_yield}% and the 10-year Treasury, plus the home country's sovereign spread (the site's one "
                 "hurdle). Compounding below NAV "
                 "asks a price below an estimate of the net assets instead. The other lists keep the best {top} of the "
                 "combined ranking (of their own kind, for By kind). An AI "
                 "model (Gemini) then grades each listed company's moat and management from 1 to 5, from its own "
                 "knowledge and this site's figures. Companies with both grades at least {both} make the list (Best "
                 "businesses sets a higher bar); the others are folded under the "
                 "table and the next qualifying company takes their place. Cheap and good, Cheapest and Best "
                 "businesses walk down their ranking until at least {min_pass} pass every test. A grade changes no "
                 "score and no rank.")  # fmt: skip


# Countries the Boring businesses rule quotes for the sovereign spread (`lists/sovereign_spread.txt`), read at each report.
SPREAD_EXAMPLES = ("Brazil", "South Africa", "India", "China", "Japan", "Germany")


def _rule_values(
    cfg: Settings, hurdle: float, has_bench: bool, borrow_rate: float, treasury: float | None, appraised: int = 0
) -> dict:
    """The thresholds the tabs' sentences quote (`templates/list_rules.html.j2`), formatted once."""
    g = lambda v: f"{v:g}"  # noqa: E731
    return {
        "among": " among the benchmark's companies" if has_bench else "",
        "agent_n": ap.AGENT_N, "agent_appraised": f"{appraised:,}",
        "treasury": "n/a" if treasury is None else f"{treasury:.2f}",
        "top": f"{cfg.highlight_top_fraction:.0%}",
        "n": g(sc.SHORTLIST_N), "fcf": g(sc.SHORTLIST_MIN_FCF_POS), "beneish": g(sc.SHORTLIST_MAX_BENEISH),
        "accruals": g(sc.SHORTLIST_MAX_ACCRUALS), "incremental": g(sc.SHORTLIST_MIN_INCREMENTAL_ROIC),
        "net_debt": g(sc.SHORTLIST_MAX_NET_DEBT_EBIT), "cover": g(sc.SHORTLIST_MIN_INTEREST_COVER),
        "equity": g(sc.SHORTLIST_MIN_EQUITY_ASSETS), "roic": g(sc.SHORTLIST_MIN_ROIC),
        "value": g(sc.SHORTLIST_MIN_VALUE), "quality": g(sc.SHORTLIST_MIN_QUALITY),
        "estimate_cut": g(-cfg.estimate_cut_pct), "revenue_fall": g(-cfg.dislocation_revenue_change_min),
        "ebit_fall": g(-cfg.dislocation_ebit_change_min),
        "net_debt_equity": g(sc.SHORTLIST_MAX_NET_DEBT_EQUITY), "leader_share": g(sc.SHORTLIST_LEADER_SHARE * 100),
        "leader_min": g(sc.SHORTLIST_LEADER_MIN), "hurdle": g(round(hurdle, 1)),
        "spreads": ", ".join(f"{c} {sovereign_spread(c):.1f}" for c in SPREAD_EXAMPLES),
        "grade_both": g(grading.MIN_BOTH), "grade_top": g(grading.SHORTLIST_MIN_TOP),
        "grade_best": g(grading.BEST_MIN_BOTH), "cheapest_both": g(grading.CHEAPEST_MIN_BOTH),
        "cheap_yield": g(sc.CHEAP_MIN_SHARE_YIELD),
        "asset_min_roic": g(cfg.asset_play_min_roic),
        "deep_pb": g(sc.DEEP_DISCOUNT_MAX_PRICE_TO_BOOK), "deep_mgmt": g(DEEP_MIN_MGMT),
        "nav_compounding": g(sc.NAV_COMPOUNDING_MIN), "nav_max": g(sc.NAV_MAX_PRICE),
        "fire_max": g(sc.FIRE_SALE_MAX_PRICE), "nav_check_pb": g(sc.NAV_CHECK_MAX_PRICE_TO_BOOK),
        "nav_check_asset_pb": g(sc.NAV_CHECK_ASSET_MAX_PRICE_TO_BOOK),
        "net_cash_min": g(cfg.net_cash_min_pct), "income_dip": g(round((1 - sc.INCOME_HELD) * 100)),
        "min_years": cfg.improver_min_years,
        "operating_min_roic": g(sc.OPERATING_MIN_ROIC), "operating_min_yield": g(sc.OPERATING_MIN_YIELD),
        "operating_max_dip": g(sc.OPERATING_MAX_DIP * 100),
        "fast_min_growth": g(sc.FAST_MIN_OE_GROWTH), "fast_min_yield": g(sc.FAST_MIN_YIELD),
        "fast_min_revenue": g(sc.FAST_MIN_REVENUE_GROWTH),
        "list_min_incremental": g(sc.LIST_MIN_INCREMENTAL_ROIC), "max_margin_loss": g(sc.MAX_MARGIN_LOSS),
        "borrow_rate": f"{borrow_rate:.2f}",
        "boring_industries": ", ".join(_read_lines(sc.BORING_INDUSTRIES)).lower(),
        "income_wht": g(sc.INCOME_MAX_WHT), "income_years": sc.INCOME_MIN_YEARS,
        "income_yield": g(sc.INCOME_MIN_YIELD), "income_roic": g(sc.INCOME_MIN_ROIC),
        "income_payout": g(sc.INCOME_MAX_PAYOUT * 100), "income_growth_cap": g(sc.INCOME_GROWTH_CAP),
        "special_ratio": g(dividend_record.SPECIAL_RATIO),
        "recession_fall": g(sc.RECESSION_MAX_FALL),
        "recessions": " and ".join(str(y) for y, _, only in dividend_record.recessions() if not only),
        "recession_exempt": "; ".join(
            f"{y} not for {', '.join(sorted(m + 's' for m in exempt))}" for y, exempt, _ in dividend_record.recessions()
            if exempt
        ),
        "downturns": "; ".join(
            f"{y} for {', '.join(sorted(only)).lower()}" for y, _, only in dividend_record.recessions() if only
        ),
        "min_pass": MIN_ALL_PASS, "the_list_n": THE_LIST_N, "the_list_grade": g(THE_LIST_MIN_GRADE),
        "the_list_cash_mgmt": g(THE_LIST_CASH_MGMT),
        "the_list_score": g(THE_LIST_MIN_SCORE),
        "the_list_sources": ", ".join(list_label(n) for n in THE_LIST_SOURCES[:-1])
        + " or " + list_label(THE_LIST_SOURCES[-1]),
        "rate_span": g(intrinsic.RATE_MAX - intrinsic.RATE_MIN),
        "wide_spread": g(intrinsic.WIDE_SPREAD),
        "reit_cover": g(sc.REIT_MIN_INTEREST_COVER), "reit_net_debt": g(sc.REIT_MAX_NET_DEBT_EBIT),
        "utility_cover": g(sc.UTILITY_MIN_INTEREST_COVER), "utility_net_debt": g(sc.UTILITY_MAX_NET_DEBT_EBIT),
    }  # fmt: skip


# Pills that merely repeat the tab's own identity or its leading columns are omitted on that tab (kept in the full ranking).
# Note: Real estate & Utilities keeps the REIT and utility pills so readers can tell the two kinds apart.
TAB_REDUNDANT_PILLS: dict[str, frozenset[str]] = {
    "compounders": frozenset({"★ compounder"}),
    "below_book": frozenset({"below NAV", "below book"}),
    "banks": frozenset({"bank"}),
    "insurers": frozenset({"insurer"}),
}


def _list_rows(h: Highlights, tab: Tab) -> list[dict]:
    """A tab's rows: its top `n`, plus the top `n` among companies of zero-withholding countries marked `extra`
    (shown only by the "No dividend tax" switch, so the list stays full when it is on); below the grade bar last."""
    base, zero = h.shown(tab.name), h.shown(tab.name, zero=True)
    extra = zero[~zero["Ticker"].isin(base["Ticker"])]
    both = pd.concat([base, extra]) if len(extra) else base
    both = both.assign(_fails=fails(both)).sort_values(["_fails", tab.sort], kind="stable")
    rows = summary_rows(both, tab.columns)
    extras = set(extra["Ticker"])
    redundant = TAB_REDUNDANT_PILLS.get(tab.key, frozenset())
    shown_cols = {c[1] for c in tab.columns}
    has_grade_cols = {"Grade_Moat", "Grade_Mgmt"} <= shown_cols
    if "Dividend_WHT" in shown_cols:  # the column says it: no pill repeating it (Nov 15, 2026)
        redundant = redundant | {WHT0_LABEL}
    for r, (_, row) in zip(rows, both.iterrows(), strict=True):
        r["extra"] = r["ticker"] in extras
        r["fails"] = bool(row["_fails"])
        if redundant:
            r["pills"] = [p for p in r["pills"] if p["label"] not in redundant]
        gp = grade_pill(row)
        if not (has_grade_cols and gp["cls"] == "pill-grade"):
            r["pills"].append(gp)
        if (check := check_pill(row)) is not None:
            r["pills"].append(check)
        if isinstance(row.get("The_List_Why"), str):  # The List: each list it came from and its place, in a column
            r["why"] = []
            for seat in row["The_List_Why"].split(" · "):
                src, _, place = seat.rpartition(" #")
                r["why"].append({"label": seat, "cls": "pill-src",
                                 "why": f"Place {place} among {src}'s companies that pass every test of The List."})  # fmt: skip
        if tab.key == "agent_picks" and r["fails"]:
            over = pd.to_numeric(row.get("Agent_Price_to_Max"), errors="coerce")
            r["pills"].append(
                {"label": "price not comparable", "cls": "pill-grade-low",
                 "why": "The price moved too far to compare with the appraisal's (a split or a change of unit)."}
                if pd.isna(over) else
                {"label": "price too high", "cls": "pill-grade-low",
                 "why": "The business passes the agent's gates; today's price is above the most it would pay."}
                if over > 1 else
                {"label": "watch", "cls": "pill-grade-low",
                 "why": "The price has come within the maximum since the appraisal; the verdict has not been redone."}
            )  # fmt: skip
        if tab.key == "margin_of_safety":
            r["line"] = value_line.svg(
                row.get("currentPrice"),
                row.get("IV_1"),
                row.get("IV_2"),
                spread=row.get("IV_Spread"),
                growth=row.get("IV_Growth"),
            )
            r["why"] = [{"label": x, "cls": "pill-src", "why": f"Passes the grade and the check on {x}."}
                        for x in str(row.get("MoS_From") or "").split(" · ") if x]  # fmt: skip
            if row.get("IV_Trap") == "possible":
                r["pills"].append({"label": "trap: possible", "cls": "pill-grade-low",
                                   "why": str(row.get("IV_Trap_Reason") or "")})  # fmt: skip
            spread = pd.to_numeric(row.get("IV_Spread"), errors="coerce")
            if spread > intrinsic.WIDE_SPREAD:
                r["pills"].append({"label": "wide range", "cls": "pill-grade-low",
                                   "why": f"The two estimates are {spread:.0f}% apart; the lower one counts."})  # fmt: skip
        missing = sc.untested(row) if tab.key in sc.UNTESTED_TABS else []
        if missing:
            r["pills"].append({"label": f"untested: {len(missing)}", "cls": "",
                               "why": f"No figure for: {', '.join(missing)}. The test that reads it was passed "
                                      "untested (a missing figure passes); check it in the filings."})  # fmt: skip
    return rows


def _shares(values: pd.Series, weights: pd.Series | None = None) -> pd.Series:
    """Each value's share of the whole, %, largest first (weighted by `weights` when given; blanks left out)."""
    w = pd.Series(1.0, index=values.index) if weights is None else pd.to_numeric(weights, errors="coerce")
    keep = values.notna() & w.notna() & (w > 0)
    totals = w[keep].groupby(values[keep]).sum()
    return (totals / totals.sum() * 100).sort_values(ascending=False) if totals.sum() > 0 else totals


MIX_MAX_CAP_B = 20000.0  # B$: a "market" company above this is a bad quote (7523.T showed 59,000), not a weight


def list_mix(rows: pd.DataFrame, market: pd.DataFrame, top: int = 3) -> list[dict]:
    """The List's mix against the market (user's choice, Nov 9, 2026: over 5 years the countries, sizes and currencies
    can move results as much as the picks): for country, size class (`index_charts.CAP_CLASSES`) and currency, The
    List's largest shares (each row counts once: equal weights, as a reader would buy them) beside the same share of
    `market` weighted by market cap (the benchmark's companies, close to a global index), then "other"."""
    names = [c for c, _, _ in index_charts.CAP_CLASSES]
    market = market[~(pd.to_numeric(market["Market Cap"], errors="coerce") > MIX_MAX_CAP_B)]

    def size(df: pd.DataFrame) -> pd.Series:
        caps = pd.to_numeric(df["Market Cap"], errors="coerce")
        return index_charts.market_cap_class(caps).map(lambda k: names[int(k)]).where(caps > 0)

    out = []
    for label, pick in (
        ("Countries", lambda df: df["country"]),
        ("Size", size),
        ("Currencies", lambda df: df["currency"]),
    ):
        try:
            mine, theirs = _shares(pick(rows)), _shares(pick(market), market["Market Cap"])
        except KeyError:  # a frame without the column
            continue
        if mine.empty:
            continue
        parts = [f"{k} {v:.0f}% (market {theirs.get(k, 0.0):.0f}%)" for k, v in mine.head(top).items()]
        rest = mine.iloc[top:].sum()
        if rest > 0.5:
            parts.append(
                f"other {rest:.0f}% (market {100 - theirs.reindex(mine.head(top).index).fillna(0).sum():.0f}%)"
            )
        out.append({"label": label, "text": "; ".join(parts)})
    return out


def tab_views(h: Highlights) -> list[dict]:
    """Every tab as the index page shows it, in `TABS` order: label, panel id, heading, group, prose macro, rows,
    pass counts (base and zero-withholding), total (the stored `name` stays out of sight, `Tab.label`)."""
    out = []
    for t in TABS:
        rows = _list_rows(h, t)
        pass_count = sum(1 for r in rows if not r["extra"] and not r["fails"])
        wht0_pass_count = sum(1 for r in rows if r["wht0"] and not r["fails"])
        out.append(
            {
                "name": t.label or t.name,
                "panel": t.panel,
                "heading": t.label or t.heading or t.name,
                "key": t.key,
                "group": t.group,
                "ranked": t.ranked,
                "rows": rows,
                "total": h.total(t.name),
                "pass_count": pass_count,
                "wht0_pass_count": wht0_pass_count,
                "headers": headers(t.columns),
                "funnel": h.funnel(t.name),
                "mix": list_mix(h.shown(t.name), h.frame) if t.key == "the_list" else [],
            }
        )
    return out


def tab_groups(top: str) -> dict[str, dict[str, str]]:
    """The rows of tabs (`highlights.GROUPS`): key -> heading and its one line, the best fraction filled in."""
    return {k: {"heading": head, "note": note.format(top=top)} for k, (head, note) in GROUPS.items()}


def _newest_data(df: pd.DataFrame) -> str | None:
    """The run's newest data (price refresh or full fetch), as each company page states its own (`_data_date`)."""
    cols = [c for c in ("Price_At", "Fetched_At") if c in df.columns]
    stamps = (
        pd.concat([pd.to_datetime(df[c], errors="coerce") for c in cols]) if cols else pd.Series(dtype="datetime64[ns]")
    )
    newest = stamps.max()
    return newest.strftime("%Y-%m-%d") if pd.notna(newest) else None


def _span(values) -> dict[str, str] | None:
    """Oldest and newest of `values` (dates or date strings) as YYYY-MM-DD, None when there is none."""
    stamps = pd.to_datetime(pd.Series(list(values), dtype=object), errors="coerce").dropna()
    if stamps.empty:
        return None
    return {"oldest": f"{stamps.min():%Y-%m-%d}", "newest": f"{stamps.max():%Y-%m-%d}"}


def _saved_asof(path: Path) -> str | None:
    """The `asof` date a saved rate file (`fx.get_treasury_yield`, `fx.get_borrow_rate`) records, None if unreadable."""
    try:
        return json.loads(path.read_text(encoding="utf-8")).get("asof")
    except (OSError, ValueError, AttributeError):
        return None


def data_freshness(df: pd.DataFrame, data_dir: Path, price_days: int = 7) -> dict[str, object]:
    """When each block of the page's data was last updated, so the front page does not pass one date for all:
    company figures (`Fetched_At`), prices (the newer of `Price_At` and `Fetched_At`, by company: the span of those
    within `price_days` of the newest, and `prices_stale` the count of older ones), the AI
    grades, checks and value estimates (their dates on the companies that have one), and the saved rates the lists
    read."""

    def col(name: str) -> pd.Series:
        return df[name] if name in df.columns else pd.Series(dtype=object)

    fetched = pd.to_datetime(col("Fetched_At"), errors="coerce")
    priced = pd.to_datetime(col("Price_At"), errors="coerce").reindex(fetched.index)
    prices = priced.where(priced >= fetched, fetched).dropna()
    recent = prices >= prices.max() - pd.Timedelta(days=price_days) if len(prices) else prices.astype(bool)
    checks = pd.concat([col(c) for c in df.columns if c.startswith("Check_") and c.endswith("_Date")] or [col("")])
    return {
        "statements": _span(fetched),
        "prices": _span(prices[recent]),
        "prices_stale": int((~recent).sum()),
        "grades": _span(col("Grade_Date")),
        "checks": _span(checks),
        "estimates": _span(col("IV_Date")),  # not "values": Jinja would read dict.values
        "treasury": _saved_asof(data_dir / "treasury_yield.json"),
        "borrow": _saved_asof(data_dir / "borrow_rate.json"),
    }


def _day(when: pd.Timestamp) -> str:
    return f"{when.day} {when:%B %Y}"


def forward_dates() -> dict[str, str]:
    """The forward test's dates for the front page (`forward.START`, `forward.FROZEN_ON`): it starts the day after
    `START` (user's choice, Dec 4, 2026: the method is refined until Dec 30 and the test starts with 2027)."""
    return {
        "day": _day(fw.START + pd.Timedelta(days=1)),
        "frozen": _day(fw.FROZEN_ON),
        "close": _day(fw.last_close(fw.START)),
        "started": pd.Timestamp.now().normalize() > fw.START,
    }


def build_site(
    df: pd.DataFrame,
    cfg: Settings,
    out_dir: Path | None = None,
    bench: pd.DataFrame | None = None,
    held: frozenset[str] = frozenset(),
    watched: frozenset[str] = frozenset(),
    index_only: bool = False,
    companies_only: bool = False,
    tickers: set[str] | None = None,
    forward: str | None = None,
    macro: str | None = None,
    highlights: Highlights | None = None,
) -> Path:
    """Write the full site into `out_dir` (default `cfg.site_dir`); returns the index path.

    `bench` (the ranked benchmark) is drawn behind the run in the quadrant and histograms; `held`
    (the portfolio's tickers) and `watched` (the watchlist's tickers) are marked in the tables and on their own pages.
    `index_only`: generate only index.html and static assets, skipping all company pages (~1.5s).
    `companies_only`: generate only company pages in companies/.
    `tickers`: generate only company pages for specific tickers.
    `forward`: the label of the header's link to forward.html (the forward test, `report.forward_page`), None for none.
    `highlights`: the tabs' members when the caller computed them already (`Highlights.compute(df, cfg, bench)`).
    """
    out_dir = Path(out_dir or cfg.site_dir)
    h = highlights or Highlights.compute(df, cfg, bench)
    comp_dir = out_dir / "companies"
    comp_dir.mkdir(parents=True, exist_ok=True)

    # Only prune obsolete files that are no longer in df (never wipe valid existing company pages)
    if not index_only and tickers is None and not companies_only:
        valid = {slug(t) for t in df["Ticker"]}
        for old in comp_dir.glob("*.html"):
            if old.stem not in valid:
                old.unlink()

    for name in STATIC_FILES:
        shutil.copy2(TEMPLATE_DIR / name, out_dir / name)

    env = _env()
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    df = h.frame
    periods = report_periods(df, cfg)
    places_map = h.places_structured()
    df = df.assign(
        Grade_Shortlisted=df["Ticker"].isin(h.shown(SHORTLIST)["Ticker"]),
        On_Lists=df["Ticker"].map(h.places()),  # in the row, so a page follows its lists (fingerprint)
        On_Lists_Links=df["Ticker"].map(lambda t: json.dumps(places_map[t]) if t in places_map else None),
    )
    columns = [c for c in summary_columns(df) if c[1] not in HIDDEN_IN_RANKING]
    has_bench = bench is not None and not bench.empty
    top = f"{cfg.highlight_top_fraction:.0%}"

    index = env.get_template("index.html.j2").render(
        date=stamp,
        period=period_range(df, periods),
        n_companies=len(df),
        n_countries=int(df["country"].nunique()) if "country" in df.columns else 0,
        n_ranked=int(df["Rank"].notna().sum()) if "Rank" in df.columns else len(df),
        data_date=_newest_data(df),
        fresh={
            "statements_days": cfg.max_cache_age_days,
            "per_run": cfg.max_full_fetches,
            "price_days": cfg.price_refresh_days,
            "ai_days": grading.MAX_AGE_DAYS,
            **data_freshness(df, cfg.data_dir, cfg.price_refresh_days),
        },  # fmt: skip
        vq_corr=fmt(index_charts.map_correlation(df), "+.2f"),
        n_map=len(index_charts.map_points(df)),
        bench_note=benchmark_note(df),
        has_bench=has_bench,
        quadrant=index_charts.quadrant_html(df, bench),
        histograms=index_charts.histogram_divs(df, bench, held=held, watched=watched),
        tabs=tab_views(h),
        groups=tab_groups(top),
        rule=_rule_values(
            cfg,
            h.hurdle,
            has_bench,
            h.borrow_rate,
            h.treasury_yield,
            int(h.frame["Agent_Appraised"].max()) if "Agent_Appraised" in h.frame.columns else 0,
        ),
        top_list_lead=TOP_LIST_LEAD,
        top_list_note=TOP_LIST_NOTE.format(
            top=top,
            liquid=f"${cfg.list_min_traded_usd / 1e3:,.0f}k",
            record_years=sc.RECORD_MIN_YEARS,
            listed_years=sc.LISTED_MIN_YEARS,
            cheap_yield=f"{sc.CHEAP_MIN_SHARE_YIELD:g}",
            both=f"{grading.MIN_BOTH:g}",
            min_pass=MIN_ALL_PASS,
        ),
        industries=sc.industry_averages(df, bench),
        headers=headers(columns, groups=True),
        rows=summary_rows(df, columns, groups=True),
        eager_rows=RANKING_EAGER_ROWS,
        held=held,
        watched=watched,
        forward=forward,
        macro=macro,
        forward_start=forward_dates(),
        held_slugs=sorted(slug(t) for t in held if t in set(df["Ticker"])),
        watched_slugs=sorted(slug(t) for t in watched if t in set(df["Ticker"])),
    )
    if not companies_only:
        _write_index(index, out_dir)
        df.to_csv(out_dir / "full_analysis.csv", index=False)

    if index_only:
        log.info("Front page written to %s (skipped company pages)", (out_dir / "index.html").resolve())
        return out_dir / "index.html"

    write_company_pages(df, cfg, out_dir, periods, h.treasury_yield, stamp, held=held, watched=watched, tickers=tickers)
    return out_dir / "index.html"
