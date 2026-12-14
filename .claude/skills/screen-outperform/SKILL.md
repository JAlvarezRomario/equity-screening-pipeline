---
name: screen-outperform
description: Select the top N candidate tickers from the fq pipeline universe with the highest a priori probability of passing `outperform-15y` (OUTPERFORM CANDIDATE), using price-aware valuation metrics internally while outputting ONLY a shuffled list of ticker symbols so the downstream `outperform-15y` appraisal remains strictly price-blind. Use when the user asks for new candidates, a next batch, or which tickers to appraise next with outperform-15y. Not for appraising or valuing a ticker (that is outperform-15y) and not for the site's lists.
---

# screen-outperform

Stage 1 feeder for `outperform-15y`. Solves the core trade-off between **screening efficiency** (entry multiple is half of the 15-year return identity) and **price-blind appraisal integrity** (the appraiser must never know a stock's price, yield, or Value rank before writing its bear/base/bull cases).

## Why this skill exists (empirical calibration, Dec 10, 2026)
In a 25-company strictly price-blind benchmark run (all high-Quality, Moat/Management ≥ 3.5, passed earnings checks):
- Only **2 of 25** cleared `OUTPERFORM CANDIDATE` (`2161.HK` at 14.20% base IRR / 71% P(≥4), and `3306.HK` at 12.79% / 64%).
- **Both** winners had equity-level `EPV_Per_Share_Yield ≥ 10.7%` (P/OE ≤ 9.3x) and `Value_Score ≥ 91`.
- **Zero** companies with `EPV_Per_Share_Yield < 9%` cleared the `outperform-15y` hurdles of the time (10.96% base IRR and 5.96% bear floor), even #1 Quality (`MEDP`, 3.17% yield → 3.81% IRR) and #2 Quality (`MCK`, 4.60% yield → 6.15% IRR).
- The **bear floor of the time (5.96% USD IRR)** was the binding constraint: without an entry yield near ≥ 8–10% (or NAV/Price ≥ 0.85x for holdings/financials), multiple compression in the bear case almost always drags bear IRR below 5.96%.
- The bar has moved since (Dec 11 and Dec 14, 2026): base ≥ max(S&P base + 4, 10%) + country spread and bear ≥ max(S&P bear, 4%) + spread; at the Dec 14 index inputs both minimums bind (10% and 4%, plus spread). The calibration above still ranks cheapness first; its thresholds were not re-fitted.
- Equity-level `EPV_Per_Share_Yield` predicts 15-year per-share IRR far better than EV-based `Owner_Yield`, because excess cash does not compound (it only adds a haircut terminal cushion in Year 15).
- `Revenue_Per_Share_CAGR` must be weighted alongside `Per_Share_Compounding` so mature firms with one-off buybacks or margin rebounds (`2782.T`, `2875.T`, `PNDORA.CO`) do not slip through and fail the Year-10 real USD growth gate.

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
- `--explain` is strictly for human inspection or post-mortem calibration outside of an active appraisal session. Never run `--explain` and then appraise those same tickers in the same context.

## Usage

Run from the project root:

```bash
# Default: top 25 from benchmark (graded or ungraded, excluding already-analysed tickers), shuffled blind list
uv run python .claude/skills/screen-outperform/scripts/screen.py --top 25

# Graded-only (Moat & Management >= 3.25) on one line, ready to hand to outperform-15y
uv run python .claude/skills/screen-outperform/scripts/screen.py --top 25 --graded-only --line

# Tighter cheapness bar (e.g. EPV_Per_Share_Yield >= 10%) and tighter country cap
uv run python .claude/skills/screen-outperform/scripts/screen.py --top 15 --min-epv-yield 10.0 --max-per-country 3

# Portfolio set
uv run python .claude/skills/screen-outperform/scripts/screen.py --set portfolio --top 10
```

## Scoring Prior (v3 — calibrated on 73 analyses, Dec 10, 2026)
Across 73 analysed companies (Batch 1 blind, Batch 2 graded screened, Batch 3 ungraded screened), the empirical separators between `year10` passers and rejects were:
- **Earnings smoothness & trajectory:** `year10` passers had median `Owner_Smoothness = 0.60` vs. `0.45` (rejects), `Owner_Trend = +0.91` vs. `0.00`, and `ROIC_Trend = +3.37` vs. `+0.93`. Lumpy contract peaks (`BBW.SI`), seismic/refining cycles (`PSD.TO`, `TUPRS.IS`), and operational breakdowns (`HEM.ST`, `3962.T`) show up immediately in low smoothness or flat/negative trend.
- **Fundable growth (`(1 - payout) × ROIC + buybacks`):** passers averaged `13.5%` vs. `11.7%` for rejects; high-payout cash cows with moderate ROIC (`TUPRS.IS`, `PSD.TO`, `0837.HK`) cannot retain enough capital to clear 1.5x real USD in 10 years.
- **Excess-cash hoarding is a trap above ~35%:** passers had median `Excess_Cash / MarketCap = 12.9%` vs. `28.6%` for rejects (`8066.T` 62%, `KARE.AT` 56%, `1585.HK` 49%, `2869.HK` 49%).
- **Vetting matters:** ungraded stocks in Batch 3 had a ~70% qualitative reject rate (unapplied splits like `3193.T`, VIEs like `YB`, one-off contracts, commodity refiners) vs. ~25–30% for graded/checked stocks.

**Caveat (Dec 11, 2026):** this calibration was made under `outperform-15y`'s old Year-10 gate (1.5x real per-share growth). That gate is now a durability gate (1.0x base, 0.7x bear): a cheap business that only holds its earnings power after inflation can pass. The finding that high-payout cash cows fail reflected the old gate, not their returns; hence the cash-cow route below.

Accordingly, `screen.py` v3 applies:
1. **Hard Gates:** `Data_Suspect != True`, `Distress != True`, `Accounting_Flag != True` (operating), `Effective_MarketCap >= $50m`, `ROIC_Norm >= 10%`, `Revenue_Per_Share_CAGR >= 8%` (or `Per_Share_Compounding >= 10%`), clean `Beneish_M <= -1.78`, `FCF_Conversion >= 0.65`, `NetDebt_to_EBIT <= 4.0`, `Quality_Score >= 65`, `EPV_Per_Share_Yield` in `[8%, 45%]` (`asset_heavy` may pass on `NAV/Price` in `[0.85, 3.5]` instead), no failed earnings/book check. NAV-lens models (`holding`, `bank`, `insurer`, `float`, `client_cash`) pass on `NAV/Price` in `[0.85, 3.5]` (the parquet stores it in %; the script converts) with ex-dividend book growth per share ≥ 7%, and fill at most 30% of the picks (`--max-nav-share`) until NAV-lens appraisals exist to calibrate them; no Moat/Management grade `< 3.25`, and automatic exclusion of all tickers in `output/analyses/history.json`.
   - **Cash-cow route** (instead of the revenue/per-share growth gate, operating firms only): `EPV_Per_Share_Yield` ≥ 12%, `Owner_Trend` ≥ 0, `Per_Share_Compounding` ≥ 0 (flat or better in real terms), `Owner_Smoothness` ≥ 0.45; all other gates still apply. Shown as `Route = cash_cow` under `--explain`.
2. **Composite Prior (0–100):** (cash cows: 55% cheapness, 23% steadiness — smoothness, trend, buybacks — and 22% quality)
   - **40% Cheapness:** `EPV_Per_Share_Yield` (8%–18%+), `Value_Score`, and a modest cushion bonus for healthy net cash (capped at 25% of mcap) — or `Effective_NAV_to_Price` for NAV-lens.
   - **38% Year-10 Runway & Smoothness:** `Revenue_Per_Share_CAGR` (25%), `Per_Share_Compounding` (25%), `Fundable_G = (1 - payout) × ROIC + buybacks` (20%), `Owner_Smoothness` (15%), `Owner_Trend` (10%), `Share_Reduction_Rate` (5%) — or ex-dividend `Book_Per_Share_Compounding` for NAV-lens.
   - **22% Quality & Durability:** `Quality_Score`, `ROIC_Norm`, `ROIC_Trend`, Moat/Management average.
   - **Vetting Bonuses:** `+6 pts` for graded Moat/Mgmt `>= 3.5`, `+4 pts` for passed earnings/book check (so pre-vetted stocks naturally rise above ungraded ones without excluding ungraded gems).
   - **Owner alignment (Dec 12, 2026):** up to `+5 pts` when insiders hold 10–60% (`heldPercentInsiders`; a ramp from 10% to the full bonus at 20%, nothing above 60%). Founder-led firms beat by about 4.4% a year after controls (Fahlenbrach 2009) and family-controlled firms by about 3% a year, 5.4% among small caps (Credit Suisse Family 1000), per `REFERENCES/Screening Long-Term Market Outperformers.pdf`. A bonus, never a gate: above 60% control (a vote/cash-flow wedge, related parties, a thin float) weighs more than alignment, and Yahoo's figure also counts a parent's block, so `outperform-15y`'s business gate says who the owner is. Operating firms only: in a bank or insurer the insider block is mostly a state, a parent or a foundation (China Construction Bank's 58% is Central Huijin). Shown as `Insiders_Pct` under `--explain`.
   - **Penalties:** `Peak_Margin` (−6 pts), `Cyclical` (−5 pts), idle cash hoarding `Excess_Cash / MarketCap > 35%` (−6 pts), and high-inflation FX drag `Excess_Inflation_10Y > 5%` (−6 pts).
3. **Closed-loop workflow with `history.py`:**
   - `screen.py --top 20 --line` → select only **new** tickers blindly (graded/checked rise to the top automatically; pass `--graded-only` to restrict strictly to graded firms).
   - Run `outperform-15y` on the new batch.
   - `history.py refresh --exclude <new batch>` → live-price refresh prior `OUTPERFORM CANDIDATE` and `WATCH` tickers (never re-appraising, never touching `REJECT`s).
   - `history.py report --batch <new batch>` → combined ranked table of the new batch + all active `OUTPERFORM CANDIDATE`s (including any promoted `WATCH`es).
