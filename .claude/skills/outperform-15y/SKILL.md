---
name: outperform-15y
description: Judge whether one or more user-chosen tickers, bought today and held untouched for 15 years, are likely to beat the S&P 500's total return by at least 4 points a year. Reads the fq pipeline's stored output (statements, metrics, moat and management grades, earnings and book checks), appraises blind to the share price, appraising on owner earnings and, for holdings and financials, on NAV per share, then reveals the price and computes 15-year IRRs, the probability of outperforming and a maximum buy price. Use when the user asks to analyse, appraise or vet tickers from the benchmark (or portfolio) for a long buy-and-hold against the S&P 500.
---

# outperform-15y

Question for each ticker: **bought at today's price and held for 15 years without touching it, how likely is it
that the stock's total return per share in US dollars beats the S&P 500's by at least 4 points a year?**

The method is adapted from `REFERENCES/Price-Blind Value Investing Framework.md`, used as a reference and not followed
to the letter. `references/method.md` explains what was kept, what was changed and how to read the pipeline's
columns. Read it before the first ticker of a session.

## Rules
- **Sources.** The pipeline's stored statements, grades and checks, read through `dossier.py`; your own knowledge;
  and **at most 2–3 targeted web searches per ticker** (recent business developments, governance and succession,
  M&A and name changes, regulatory shifts).
- **Freshness first.** The dossier's data-freshness flags take the searches first: a split or share-count change, a
  newer quarter or annual report than the pipeline holds, a grade or AI passes on an older report or share basis.
  Settle each with the live facts the dossier prints; where those do not suffice, spend a search on it (the newest
  quarter's headline figures, why the share count moved).
- **Strictly price-free until the reveal.** Yahoo is read **only through `dossier.py`** (it prints the live share
  count, splits and report dates and nothing priced). Never call `yfinance` yourself (`.info`, `fast_info`, quote
  pages all carry the price and market cap). Never search for share price, market cap, valuation multiples, P/E,
  analyst targets or stock performance; phrase searches toward company releases and reports (for example,
  `<company> annual report 2026 results`). If `sp500.json` is more than 3 months old, make **one** search for the
  S&P 500's trailing P/E and dividend yield and update the file (see its `refresh` field).
- **Price-blind until the appraisal is written.** Before the reveal step, do not read `currentPrice`, `marketCap`,
  yields, `Value_*`, `Rank`, `MoS`, `IV*`, `beta`, `Momentum_6M`, the company pages or `full_analysis.csv`, nor the
  numbers in `data/intrinsic.parquet` (`Low/Base/High_*`, `Rate_*`, `Report_*`, the `cases` inside `Data_*`: the
  dossier gives those passes' words only). Do not
  recall the stock's price from memory either; if you know it anyway, say so in the memo. After the reveal, **never
  edit the appraisal**. The reveal stores the appraisal's hash and refuses a changed appraisal; `--reappraise` is
  only for a deliberate new appraisal (new annual report, user's request), is recorded as `edited_after_reveal`,
  and the memo must say so.
- **All arithmetic goes through the scripts.** Do not compute an IRR or a probability in prose.
- **Never re-run the pipeline** (`fq run`, `rank`, `report`, `fetch`, `grade` or `value`, `run.bat`, or `deploy.bat`).
  `reveal.py` automatically fetches the latest live price in USD from Yahoo Finance (falling back to the stored parquet
  price if offline, or with `--stored-price`). If the price is still more than 7 days old, `reveal.py` warns you.
- Nothing here feeds Value, Quality, a rank, a list or the site. It is a private memo.
- **Missing pipeline output never blocks a verdict** (user, Dec 10, 2026). When the grade, a check or the AI value
  passes are absent (the dossier's "Pending" block), appraise on what is there (statements, outside view, own
  knowledge, the allowed searches) and give the verdict you believe, OUTPERFORM CANDIDATE included. Name each
  pending piece in the memo, what it would settle, and whether it could change the verdict. Never run the pipeline
  to fill the gap; the user decides that.
- Use only the tickers the user names (confirm the list if it is ambiguous). The default set is `benchmark`; use
  `--set portfolio` (or `test`) when the user says so.

## Steps for each ticker (several tickers: one after another, then a ranked table)

All commands run from the project root.

1. **Dossier** (price-free): `uv run python .claude/skills/outperform-15y/scripts/dossier.py T1 T2 ...`
   Read the whole dossier (the full version, including both raw grading reports, is always saved to
   `output/analyses/.work/<T>_dossier.md`; stdout omits `Report_1`/`Report_2` when `Synthesis` exists and the two
   passes agreed within <0.5 points — pass `--full` to print them). If a ticker is missing,
   check the exchange suffix. It reaches Yahoo for price-free facts (use `--offline` to skip). Besides the
   statements and research it carries:
   - **Data freshness**: splits, the share count now against the statements', and newer reports than the pipeline
     holds, each mismatch a **Flag**. Per-share starts use today's share count when a flag says the basis changed;
     say in `lens_notes` which stored figure you replaced and with what.
   - **Outside view**: the Quality score and rank, the percentile on each Quality criterion within the scoring group,
     and base rates (P10 / P50 / P90) of per-share growth, ROIC and margins for the industry peers and for companies
     with a similar ROIC. The records span about 5 years, so they bound years 1–5, not 15.
   - **The pipeline's AI value passes** (appraiser and sceptic), where stored: their case, what breaks it, the five
     risk marks with reasons and the trap marks. Their own figures arrive only at the reveal. Weigh their words as
     another analyst's; form your own numbers.
2. **Choose the lens or lenses** (before any case is written; blind like the rest):
   - **earnings**: owner earnings per share compound. This is the default for operating companies.
   - **nav**: net asset value per share compounds, and the exit is a price / NAV multiple. Use it for holdings,
     asset managers, insurers, banks and asset-heavy owners, and wherever the dossier says **"Write the NAV lens
     too"**. That happens when holders own a minority of the consolidated business, or when the earnings check
     failed on accounting, because group earnings, debt and capex are then not the parent's.
   - `primary_lens`: `earnings`, `nav` or `both`; it decides which result governs. With `both`, the lower result
     decides, as the pipeline's own values use the lower of two appraisers. Choose `nav` when the earnings lens rests
     on figures that cannot be verified (for example, distributable earnings known only from the model's memory).
     The earnings lens is then still written and shown, but does not decide.
2b. **Cycle and growth capex** (blind, before any case; required when the dossier shows the "Cycle and growth capex"
   block). Reason from the system's output, not from a rule:
   - **Growth capex.** Owner earnings must add back the capex that bought growth. Where the pipeline added none, the
     block adds capex above D&A. D&A stands in for maintenance, and you have to judge it: a new mine or plant raises
     D&A, old D&A understates maintenance after inflation, and the earnings check may name a maintenance level.
   - **Where the cycle stands today.** Compare today's margin with the record (its rank, mean and median), the
     check's normal margin, the capex phase (building, ramping, harvesting), the dividend long record (specials
     mark past booms) and the reports' account of prices.
   - **Capacity.** Is today's capacity the record's? A record taken before a capacity step understates today's
     normal level. One taken mostly in a boom overstates it.
   - **The next 15 years of the cycle.** How many booms and busts are plausible, and how deep. Does the company
     still earn at the trough (its cost-curve position)? Is demand structural (growing, flat, shrinking), and does
     capital flow into the industry or leave it?
   - **What to do with it.** The start is through-cycle owner earnings at today's capacity: a mean over a full cycle,
     not a trough or a peak year. The bear case starts at a level the company can hold through a bad stretch, not at
     the worst year. Growth is the through-cycle trend, never the recovery from a trough. Booms and specials count
     through the average and the payout, never through a guessed timing. The exit multiple is on through-cycle
     earnings (lower for a cyclical). Write it all in `cycle_notes`.
3. **Gates.** Judge each one and write `pass` or `fail`, with one line of reason:
   - `forensic`: fail on any of these: a Data_Suspect that touches owner earnings; Beneish above −1.78 *with* a
     receivables or margin cause visible in the statements; Altman Z in distress together with a debt wall; FCF
     conversion below 0.6 over the record without a growth-inventory reason; net debt / EBIT above 6; a failed
     earnings check whose topics show that the earnings are *not real*. A check that fails because consolidation
     *understates* the parent's earnings is not a forensic fail; it is a reason for the NAV lens. Use judgement where
     the numbers have an innocent cause (for example, accruals in a fast grower).
   - `business`: is the moat durable for 15 years? This covers AI and disruption, regulation, and dependence on one
     customer or one person. Weigh the **Long dividend record** (payment-level unbroken years, recession falls in
     2009/2020/2015, recent cuts) when present as a 15–20 year stress test. Is capital allocated per share? Look at the share count path, buybacks against
     dilution, and acquisitions measured by ROIC excluding goodwill against ROIC. Weigh governance and the control
     wedge (insider and holder stakes, related parties mentioned in the reports).
     **Cash reaches the holder:** a business that does not grow is worth only what it pays out. Where the base case
     grows little (below about 3% a year real), the record must show the cash returned (dividends, or buybacks at
     sensible prices), not hoarded or spent on acquisitions below the cost of capital; otherwise fail, naming it.
     **Circle of competence:** fail only when *no* lens can be anchored. A loss-maker with no assets of note fails;
     so does a company with neither a normal year nor a NAV that can be estimated. The NAV lens is anchored when
     reported book per share is the bear start (or the book check's "if closed" figure, when that is lower) and every
     step from book to the base NAV is a named bridge item from the book check. Name each item in the memo, with its
     source (statements, or the model's estimate).
   - `year10` (checked after step 4 with `returns.py check`), a **durability** gate, not a growth gate: on each
     governing lens, the base case per share in year 10 at least about **1.0x today's in real USD** (earnings power
     kept after inflation), and the bear case at least about **0.7x**. Growth is not required here: whether the
     price pays enough for the growth there is, or is not, is the reveal's question (at a 12% owner yield, earnings
     flat in real terms return about 15% a year). Do not inflate growth to pass; a flat business is a valid case.
     `check` prints pass, fail, or near (within 5% of the bar: your judgement, with the reason). The reveal
     recomputes it: a written pass on a computed fail is overridden to REJECT.
4. **Bear, base and bull cases** for each lens written (bear and bull read as the 10th and 90th percentiles, not the
   extremes).
   - **Earnings lens** (top-level `oe_ps0_usd` + `cases`):
     - `g1_5`, `g6_10`, `g11_15`: nominal growth of owner earnings per share in the **home currency**, % a year,
       including buybacks and dilution. Build it from volume × price × margin × share count, and test it against
       reinvestment rate × ROIIC: growth needs retained cash earning above the cost of capital. The engine caps
       nothing, so be the cap yourself. A sustained base above about 10% needs a stated runway.
     - `payout`: dividends / owner earnings. Buybacks are not a payout here; they go into growth.
     - `exit_multiple`: price / owner earnings in year 15. Use 10–12 for slow growers and at most 14–15 for durable,
       high-ROIC compounders; it is never higher because today's multiple looks high (you do not know it).
     - A base `g1_5` whose **real** rate (nominal `g1_5` less home inflation) sits above the peers' P90 of per-share
       growth (`peer_growth_p90_pct_real` in the dossier's JSON, which is real, US-terms, R²-shrunk) needs a stated
       runway in `lens_notes`; so does a base that stays above the peers' P50 for all 15 years.
     - Optional `surplus_cash_ps_usd` (earnings lens only; ignored on `nav` where cash is already inside NAV): excess
       cash per share beyond operating needs, haircut by management quality (the dossier suggests 50% when
       management ≥ 3.5, 0% below, 0 for lenders/holdings, matching `intrinsic.py`). It is deducted from the price
       paid (an equity bridge, as `intrinsic.py` adds it at present value); owner earnings must then exclude its
       interest. Set `0.0` (or omit) when cash is trapped or needed.
     - Start from the dossier's two normal years (the record's and the earnings check's). Say which one you use and
       why. The check's normal year is an AI estimate. Where the dossier also gives a through-cycle figure
       (`oe_ps0_usd_through_cycle`, after growth capex), weigh all three by the step 2b reasoning. "The lower of the
       two" is the pipeline's default, not this skill's: for a cyclical it starts at the trough.
   - **NAV lens** (`nav`: `nav_ps0_usd` + `cases`, same keys):
     - `g*`: NAV per share growth **ex-dividend** (what the business retains, plus buybacks below NAV); the dividend
       is paid separately through `payout`, so a total-return figure here counts it twice. Anchor it on the record,
       "book value per share, yearly growth, ex-dividend" (`Book_Per_Share_Compounding`), and on ROE × retention.
       The dossier's "plus dividends" line is a total return: never `g*`. A base above the ex-dividend record needs a
       named reason, such as a fee franchise carried near zero that grows, or a cycle trough in the record.
     - `payout`: dividends / NAV (dividend per share over NAV per share).
     - `exit_multiple`: price / NAV in year 15. The default is 1.0 at the base; use about 0.8–0.9 for opaque, levered
       or related-party-heavy structures, and up to about 1.2–1.3 only for a NAV that compounds above 12% with clean
       governance.
     - Start at the book check's going-concern NAV, or at reported book if it does not pass. The bear case starts at
       reported book or lower (`nav_ps0_usd` per case).
   - Optionally `oe_ps0_usd` or `nav_ps0_usd` per case, when the bear case should start lower.
   - Shared fields: `fx_drift_pct` (the dossier's relative-PPP suggestion, which uses recent inflation; for 15 years,
     usually halve it and keep it within ±2 for developed currencies unless there is a reason), `fx_drift_sd_pct`
     (the uncertainty of that 15-year average, points a year; the dossier suggests 0 for dollar statements, 1 for a
     calm currency, 2 otherwise; the simulation draws the drift from it), `wht_pct` (the dossier's statutory rate)
     and `us_inflation_pct`. Payouts are fractions (0.6, not 60); rates are percent; `returns.py check` rejects
     values out of range.
5. **Write the appraisal** to `output/analyses/.work/<T>_appraisal.json`:
   ```json
   {"ticker": "T", "set": "benchmark", "written_at": "<ISO time>", "primary_lens": "both",
    "fx_drift_pct": 0.0, "fx_drift_sd_pct": 1.0, "wht_pct": 25, "us_inflation_pct": 3.6,
    "oe_ps0_usd": 1.65,
    "cases": {"bear": {"g1_5": 0, "g6_10": 1, "g11_15": 1, "payout": 0.7, "exit_multiple": 9},
              "base": {"g1_5": 4, "g6_10": 3, "g11_15": 2.5, "payout": 0.6, "exit_multiple": 12},
              "bull": {"g1_5": 7, "g6_10": 5, "g11_15": 3, "payout": 0.5, "exit_multiple": 14}},
    "nav": {"nav_ps0_usd": 27.3,
            "cases": {"bear": {"nav_ps0_usd": 19.3, "g1_5": 4, "g6_10": 4, "g11_15": 4, "payout": 0.017, "exit_multiple": 0.8},
                      "base": {"g1_5": 8, "g6_10": 7, "g11_15": 6, "payout": 0.012, "exit_multiple": 1.0},
                      "bull": {"g1_5": 12, "g6_10": 10, "g11_15": 8, "payout": 0.01, "exit_multiple": 1.2}}},
    "gates": {"forensic": "pass", "business": "pass", "year10": "pass"},
    "gate_notes": {"forensic": "...", "business": "...", "year10": "..."},
    "lens_notes": "why this primary lens; the source of each start figure",
    "cycle_notes": "step 2b: growth capex, where the cycle stands, capacity, the next 15 years, the start chosen",
    "thesis": "two or three sentences", "risks": ["...", "..."]}
   ```
   Leave out `nav` for an operating company. For a pure NAV appraisal, leave out `oe_ps0_usd` and `cases` and set
   `primary_lens` to `nav`. Then run
   `uv run python .claude/skills/outperform-15y/scripts/returns.py check output/analyses/.work/<T>_appraisal.json`
   and set the `year10` gate from what it prints. Edits are allowed up to this point, but not after step 6.
6. **Reveal**: `uv run python .claude/skills/outperform-15y/scripts/reveal.py T`. For each lens it prints the IRR
   table against the S&P 500, P(beat the bar) and P(beat at all), the maximum buy price, and the base IRR with the
   exit multiple scaled by 0.75, 1.5 and 2. Then it gives the verdict from the governing lens(es) and the pipeline's
   own AI values as a cross-check. Report the exit sensitivity: it shows whether the verdict rests on the exit
   assumption. The cross-check section (after the reveal, price known) shows: each AI pass's low / base / high per
   share (before the pipeline's guards), its base after the guards, its rate and its base growth next to yours; the
   peers' price / owner earnings and price / NAV today (P10 / P50 / P90) next to the exit multiples you chose blind;
   the Value score and ranks; and the site lists it is on. If the cross-check is far from your base case, say so in
   the memo and why; do not change the appraisal.
   The bar: base ≥ max(S&P base + 4, 10%) + the country's sovereign spread over the US; bear ≥ max(S&P bear, 4%) +
   the same spread (the stock's P10 against the index's P10). P(beat) is measured against the base bar. A live price more than 25% from the stored one is
   flagged `split_suspected`: settle it before trusting the verdict.
   - **OUTPERFORM CANDIDATE**: the gates pass, base ≥ the bar and bear ≥ the floor (on the governing lens).
   - **WATCH**: the business passes, but the price is above the maximum buy price. The memo gives that price.
   - **REJECT**: a gate failed. Name it.
7. **Memo**: write `output/analyses/<YYYY-MM-DD>_<T>.md` from the template below, then give a 3–5 line summary in
   the chat. Anything worked out after the reveal (another lens, other assumptions) goes in a section headed
   "After the reveal (not blind)" and never changes the verdict.

With several tickers, end with a table sorted by P(beat the bar): ticker, verdict, base IRR, the bar, difference
from the S&P 500, P(beat the bar), price / maximum buy price, pending.

**History** (after every run, one ticker or many):
- `uv run python .claude/skills/outperform-15y/scripts/history.py sync` rebuilds `output/analyses/history.json`,
  `summary.md` and `outperform_candidates.md` from the reveals. That file holds ten: every OUTPERFORM CANDIDATE,
  then the WATCH names nearest their maximum buy price (price / max buy, lowest first). It opens with a summary table
  (ticker linked to its thesis below, company, country of incorporation, market cap, net cash or debt as % of the
  cap, dividend yield, statutory withholding, price / max buy, P(beat the bar), the thesis in one sentence). When a
  company enters the ten, add its country of incorporation to `incorporation.txt` (Yahoo keeps only the HQ).
- `history.py refresh [--exclude T ...]` re-reveals prior OUTPERFORM CANDIDATE and WATCH tickers at today's price,
  each on its own set; never re-appraises, never touches REJECTs. A flip marked "split suspected" is not a promotion
  until the per-share figures are checked. `--regate` also re-reveals each REJECT held back only by a Year-10 fail
  written before the durability gate (Dec 11, 2026), recomputing that gate from the same locked figures (`reveal.py
  --regate`; the appraisal is not edited and its verdict is marked "re-gated").
- `history.py report --batch T1 T2 ...` prints the new batch beside every active OUTPERFORM CANDIDATE.

## Memo template
```
# <Name> (<T>): 15-year hold against the S&P 500, <date>
**Verdict:** <verdict>. P(beat the bar) <x%>; base <IRR> vs bar <IRR> (S&P <IRR>). Max buy price $<p> (price $<q>, <date>).
**Pending:** <each missing piece of pipeline output and what it would settle; "none" when complete>

## Thesis
## Gates (forensic, business, Year-10), one paragraph each with the figures used
## Lens chosen and why (and the source of each start figure: statements or AI estimate)
## Cycle and growth capex (when the dossier shows the block): where the cycle stands, the next 15 years, the start chosen
## Year-10 bridge: owner earnings per share (volume × price × margin × shares, ROIIC check) and/or NAV per share (ROE × retention, buybacks, named bridge items)
## Assumptions (the appraisal's tables) and why
## Returns (per lens: table, probabilities, max buy price, exit sensitivity)
## Cross-check with the pipeline's own AI values, and where this analysis differs (AI passes by case and growth; peers' multiples today against the exit chosen; Value rank and lists)
## What would break the thesis (the 2–4 signals to re-check each annual report)
## After the reveal (not blind), only if anything was worked out after the price was seen
```
