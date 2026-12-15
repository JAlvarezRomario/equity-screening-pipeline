---
name: screen-outperform
description: Select the top N candidate tickers from the fq pipeline universe with the highest a priori probability of passing `outperform-15y` (OUTPERFORM CANDIDATE), using price-aware valuation metrics internally while outputting ONLY a shuffled list of ticker symbols so the downstream `outperform-15y` appraisal remains strictly price-blind. Use when the user asks for new candidates, a next batch, or which tickers to appraise next with outperform-15y. Not for appraising or valuing a ticker (that is outperform-15y) and not for the site's lists.
---

# screen-outperform

Stage 1 feeder for `outperform-15y`. Solves the core trade-off between **screening efficiency** (entry multiple is half of the 15-year return identity) and **price-blind appraisal integrity** (the appraiser must never know a stock's price, yield, or Value rank before writing its bear/base/bull cases).

## Why this skill exists
Entry cheapness is half of the 15-year return identity: an early price-blind run (Dec 10, 2026; 25 high-Quality,
graded, checked names) cleared only 2, both with an owner yield (`EPV_Per_Share_Yield`) above 10%; none below 9%
cleared, the #1 and #2 Quality names included. The equity-level yield predicts the per-share IRR better than the
EV-based `Owner_Yield`, because excess cash does not compound.

## How well it works (Dec 15, 2026; `--calibrate`)
On today's data, against the 366 verdicts in `output/analyses/history.json` (the appraisals, not price returns):
- 7 of the 9 OUTPERFORM CANDIDATEs pass the screen; the OC rate is about 6.7% among names that pass (12.5% on the NAV
  route) and under 1% among those that fail. About a quarter of the passing names that were appraised are REJECTs.
- The prior ranks them: by quartile of `Prior_Score`, OCs 0 / 2 / 2 / 3, median p_edge 29 / 37 / 37 / 42%,
  median diff_vs_sp 2.7 / 4.3 / 4.4 / 5.3 pts; Spearman 0.30 with p_edge and 0.29 with diff_vs_sp.
- An expected-return core (yield + faded growth) in place of the cheapness and runway blocks ranked worse (Spearman
  about 0.2) and was not adopted.
- Pool: 172 names pass, 105 of them already appraised: about 67 left.
Re-run `--calibrate` after each batch; change a gate or weight only when the reasoning holds and the figures do not
get worse.

## Selection is information (Dec 12, 2026)
Every ticker this screen hands over passed a cheapness gate (`EPV_Per_Share_Yield` ≥ 8%, or NAV/Price ≥ 0.85x), so
"it came from the screen" already tells the appraiser it is not expensive. The shuffled, figure-free output and the
anonymous numbers step of `outperform-15y` (SKILL.md 1b) narrow the leak; they cannot remove it. The screen also
picks the best past growth and returns, part of which is luck that will not repeat. The appraisal's fade toward base
rates (`outperform-15y/references/base-rates.md`) and the reveal's winner's-curse shrinkage are the counterweights.

## What this screen cannot find (Dec 12, 2026)
Compounders that start at a full multiple (owner yield below 8%: the platform, med-tech or consumer-brand winners of
past 15-year leaderboards) are left out on purpose. Growth that would justify such a price rarely lasts (Chan,
Karceski & Lakonishok; `outperform-15y/references/base-rates.md`), and `outperform-15y` caps the exit at 14–15x, so
a high entry multiple is a drag it would reject anyway. This is a known blind spot, not a defect: the method buys a
good business at a sane price and gives up the "great business at any price" winner.

## Information Firewall Rule (STRICT)
- When selecting tickers to hand to `outperform-15y`, **ALWAYS run `screen.py` WITHOUT `--explain`**.
- Default output is **shuffled ticker symbols only** — zero prices, yields, multiples, Value scores, or ranks.
- `--explain` and `--calibrate` are strictly for human inspection or post-mortem calibration outside of an active appraisal session. Never run `--explain` and then appraise those same tickers in the same context.
- Enforced in code (Dec 15, 2026): `--explain` records the tickers it showed in `output/analyses/.work/explained.json`, and `outperform-15y`'s `dossier.py` refuses them for 24 h unless `--force`, which is only for the user's explicit word.

## Usage

Run from the project root:

```bash
# Default: top 25 from benchmark (graded or ungraded, excluding already-analysed tickers), shuffled blind list
uv run python .claude/skills/screen-outperform/scripts/screen.py --top 25

# Graded-only (both graded, none below 3.0, average >= 3.25) on one line, ready to hand to outperform-15y
uv run python .claude/skills/screen-outperform/scripts/screen.py --top 25 --graded-only --line

# Tighter cheapness bar (e.g. EPV_Per_Share_Yield >= 10%) and tighter country cap
uv run python .claude/skills/screen-outperform/scripts/screen.py --top 15 --min-epv-yield 10.0 --max-per-country 3

# Portfolio set
uv run python .claude/skills/screen-outperform/scripts/screen.py --set portfolio --top 10

# HUMAN REVIEW ONLY: how the prior ranks the tickers already appraised (aggregates, no tickers)
uv run python .claude/skills/screen-outperform/scripts/screen.py --calibrate
```

## Gates and prior (v4, Dec 15, 2026)
Separators found across the early analyses (73, under the old Year-10 growth gate): smoother, rising owner earnings
(`Owner_Smoothness` 0.60 vs 0.45, `Owner_Trend` +0.91 vs 0.00), rising ROIC, more fundable growth
(`(1 - payout) × ROIC + buybacks`, 13.5% vs 11.7%), and no hoard of excess cash above about 35% of the market value.
Ungraded names were rejected about 70% of the time against 25–30% for graded and checked ones.

`screen.py` applies:
1. **Hard gates:** `Data_Suspect != True`, `Distress != True`, `Accounting_Flag != True` (operating),
   `Effective_MarketCap >= $50m`, `ROIC_Norm >= 10%`, clean `Beneish_M <= -1.78`, `FCF_Conversion >= 0.65`,
   `NetDebt_to_EBIT <= 4.0`, `Quality_Score >= 65`; grades: neither Moat nor Management below 3.0 and their average
   at least 3.25 (ungraded passes unless `--graded-only`); every ticker in `output/analyses/` is left out.
   - **Return identity** (operating firms; replaces the growth and cash-cow routes): owner yield in `[8%, 45%]`, real
     per-share growth (`Per_Share_Compounding`, revenue per share in US terms, nominal, less US inflation over
     the same years; else revenue per share CAGR) at least −1.5% a year, and yield + real growth (capped at 12) minus
     the country equity spread (`reveal.country_spread`, 1.5× the riskier of HQ and reporting economy) at least 8:
     yield + real growth + about 3% inflation against the 10% base hurdle + spread plus a point for the exit multiple.
     Below 3% real growth the yield carries the return, so owner earnings must be smooth (`Owner_Smoothness >= 0.45`)
     and not falling (`Owner_Trend >= 0`): `Route = steady`, else `growth`.
   - `asset_heavy` may pass on `NAV/Price` in `[0.85, 3.5]` instead, with revenue per share >= 8% or owner earnings
     per share >= 10% (US terms).
   - NAV-lens models (`holding`, `bank`, `insurer`, `float`; `client_cash` stays operating per `fq/settings.py`):
     `NAV/Price` in `[0.85, 3.5]` (stored in %; the script converts), real ex-dividend book growth per share >= −1.5%,
     and `Dividend_Yield + real book growth (capped at 12) - country equity spread >= 8`; at most half the picks
     (`--max-nav-share`). `max_per_country` groups China, Hong Kong and Macau using `spread_country`.
2. **Composite prior (0–100):** (steady names: 55% cheapness, 23% steadiness — smoothness, trend, buybacks — and 22%
   quality)
   - **40% Cheapness:** `EPV_Per_Share_Yield` (8%–18%+), `Value_Score`, and a modest cushion bonus for healthy net
     cash (capped at 25% of mcap) — or `Effective_NAV_to_Price` for NAV-lens.
   - **38% Runway & smoothness:** `Revenue_Per_Share_CAGR` (25%), `Per_Share_Compounding` (25%), fundable growth
     (20%), `Owner_Smoothness` (15%), `Owner_Trend` (10%), `Share_Reduction_Rate` (5%) — or ex-dividend
     `Book_Per_Share_Compounding` for NAV-lens.
   - **22% Quality & durability:** `Quality_Score`, `ROIC_Norm`, `ROIC_Trend`, Moat/Management average.
   - **Vetting bonuses:** `+6 pts` for a Moat/Management average `>= 3.5`, `+4 pts` for a passed earnings/book check.
   - **Owner alignment (Dec 12, 2026):** up to `+5 pts` when insiders hold 10–60% (`heldPercentInsiders`; a ramp
     from 10% to the full bonus at 20%, nothing above 60%). Founder-led firms beat by about 4.4% a year after
     controls (Fahlenbrach 2009) and family-controlled firms by about 3% a year, 5.4% among small caps (Credit Suisse
     Family 1000), per `REFERENCES/Screening Long-Term Market Outperformers.pdf`. A bonus, never a gate: above 60%
     control (a vote/cash-flow wedge, related parties, a thin float) weighs more than alignment, and Yahoo's figure
     also counts a parent's block, so `outperform-15y`'s business gate says who the owner is. Operating firms only:
     in a bank or insurer the insider block is mostly a state, a parent or a foundation (China Construction Bank's
     58% is Central Huijin). Shown as `Insiders_Pct` under `--explain`.
   - **Penalties:** a failed earnings check (operating) or book check (NAV lens) (−8 pts; it excluded until Dec 15:
     `3998.HK` failed it and became an OUTPERFORM CANDIDATE), `Peak_Margin` (−6), `Cyclical` (−5), idle cash
     `Excess_Cash / MarketCap > 35%` (−6), high-inflation FX drag `Excess_Inflation_10Y > 5%` (−6), and country equity
     spread (−1.5 pts per 1% spread, capped at −8).
3. **Closed-loop workflow with `history.py`:**
   - `screen.py --top 20 --line` → select only **new** tickers blindly (graded/checked rise to the top automatically; pass `--graded-only` to restrict strictly to graded firms).
   - Run `outperform-15y` on the new batch.
   - `history.py refresh --exclude <new batch>` → live-price refresh prior `OUTPERFORM CANDIDATE` and `WATCH` tickers (never re-appraising, never touching `REJECT`s).
   - `history.py report --batch <new batch>` → combined ranked table of the new batch + all active `OUTPERFORM CANDIDATE`s (including any promoted `WATCH`es).
