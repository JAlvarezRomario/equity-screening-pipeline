---
name: screen-outperform
description: Select the top N candidate tickers from the fq pipeline universe with the highest a priori probability of passing `outperform-15y` (OUTPERFORM CANDIDATE), using price-aware valuation metrics internally while outputting ONLY a shuffled list of ticker symbols so the downstream `outperform-15y` appraisal remains strictly price-blind.
---

# screen-outperform

Stage 1 feeder for `outperform-15y`. Solves the core trade-off between **screening efficiency** (entry multiple is half of the 15-year return identity) and **price-blind appraisal integrity** (the appraiser must never know a stock's price, yield, or Value rank before writing its bear/base/bull cases).

## Why this skill exists (empirical calibration, Dec 10, 2026)
In a 25-company strictly price-blind benchmark run (all high-Quality, Moat/Management ≥ 3.5, passed earnings checks):
- Only **2 of 25** cleared `OUTPERFORM CANDIDATE` (`2161.HK` at 14.20% base IRR / 71% P(≥4), and `3306.HK` at 12.79% / 64%).
- **Both** winners had equity-level `EPV_Per_Share_Yield ≥ 10.7%` (P/OE ≤ 9.3x) and `Value_Score ≥ 91`.
- **Zero** companies with `EPV_Per_Share_Yield < 9%` cleared the `outperform-15y` hurdles (10.96% base IRR and 5.96% bear floor), even #1 Quality (`MEDP`, 3.17% yield → 3.81% IRR) and #2 Quality (`MCK`, 4.60% yield → 6.15% IRR).
- The **bear floor (5.96% USD IRR)** is the binding constraint: without an entry yield near ≥ 8–10% (or NAV/Price ≥ 0.85x for holdings/financials), multiple compression in the bear case almost always drags bear IRR below 5.96%.
- Equity-level `EPV_Per_Share_Yield` predicts 15-year per-share IRR far better than EV-based `Owner_Yield`, because excess cash does not compound (it only adds a haircut terminal cushion in Year 15).
- `Revenue_Per_Share_CAGR` must be weighted alongside `Per_Share_Compounding` so mature firms with one-off buybacks or margin rebounds (`2782.T`, `2875.T`, `PNDORA.CO`) do not slip through and fail the Year-10 real USD growth gate.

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

## Scoring Prior (v2 — calibrated on 52 analyses, Dec 10, 2026)
After Batch 2 (20 screened tickers), comparing `year10` passers vs. rejects revealed three sharp empirical separators:
- **Real compounding velocity:** `year10` passers had median `Revenue_Per_Share_CAGR = 19.9%` and `Per_Share_Compounding = 18.9%` vs. `12.6%` / `10.4%` for rejects.
- **Excess-cash hoarding is a trap above ~35%:** `year10` passers had median `Excess_Cash / MarketCap = 12.9%` vs. `28.6%` for rejects (`8066.T` 62%, `KARE.AT` 56%, `1585.HK` 49%, `2869.HK` 49% all failed `year10` because idle cash hoarding signals exhausted reinvestment runway).
- **ROIC floor:** sub-10% ROIC (`JSG.L` at 8.3%) failed `year10` despite high headline yield.

Accordingly, `screen.py` v2 applies:
1. **Hard Gates:** `Data_Suspect != True`, `Distress != True`, `Effective_MarketCap >= $50m`, `ROIC_Norm >= 10%`, `Revenue_Per_Share_CAGR >= 10%` (or `Per_Share_Compounding >= 12%`), clean `Beneish_M <= -1.78`, `FCF_Conversion >= 0.65`, `NetDebt_to_EBIT <= 4.0`, `Quality_Score >= 65`, `EPV_Per_Share_Yield` in `[8%, 45%]` (or `NAV/Price` in `[0.85, 3.5]` for NAV-lens models), no failed earnings/book check, no Moat/Management grade `< 3.25`, and automatic exclusion of all tickers in `output/analyses/history.json`.
2. **Composite Prior (0–100):**
   - **40% Cheapness:** `EPV_Per_Share_Yield` (8%–18%+), `Value_Score`, and a modest cushion bonus for healthy net cash (capped at 25% of mcap) — or `Effective_NAV_to_Price` for NAV-lens.
   - **38% Year-10 Runway:** `Revenue_Per_Share_CAGR` (10%–28%, 45%), `Per_Share_Compounding` (10%–26%, 40%), `Share_Reduction_Rate` (15%) — or `NAV_Compounding` for NAV-lens.
   - **22% Quality & Durability:** `Quality_Score`, `ROIC_Norm`, Moat/Management average, passed-check bonus, minus penalties for `Peak_Margin` (−6 pts), `Cyclical` (−4 pts), and **idle cash hoarding `Excess_Cash / MarketCap > 35%` (−6 pts)**.
3. **Closed-loop workflow with `history.py`:**
   - `screen.py --top 20 --graded-only --line` → select only **new** tickers blindly.
   - Run `outperform-15y` on the new batch.
   - `history.py refresh --exclude <new batch>` → live-price refresh prior `OUTPERFORM CANDIDATE` and `WATCH` tickers (never re-appraising, never touching `REJECT`s).
   - `history.py report --batch <new batch>` → combined ranked table of the new batch + all active `OUTPERFORM CANDIDATE`s (including any promoted `WATCH`es).
