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
- **Pipeline baseline first, then challenge & extend.** Treat the pipeline's stored output in `dossier.py` (statements,
  recent quarterly trajectory `Q4`–`Q0`, accounting/anomaly diagnostics, moat and management grades, structured earnings
  and book checks, outside-view base rates) as your working baseline — do not re-derive
  what the pipeline already computed cleanly. Then perform complementary analysis targeted specifically at what the
  pipeline structurally *cannot* see (it has no web search, ~5 years of consolidated Yahoo statements, hard 8%/4%/2%
  growth caps, and a 10-year DCF). When you override a pipeline conclusion (grade, normal earnings, book bridge, or
  risk/trap mark), name the complementary evidence that justified it.
- **Sources.** The pipeline's stored statements, grades and checks, read through `dossier.py`; your own knowledge;
  and **at most 2–3 targeted web searches per ticker**. The first is always the **since-the-record** search (step 1c);
  the others are prioritized in this order:
  1. *Freshness & pipeline anomalies* (freshness flags, `Anomaly_Notes`, `CapEx_Estimated`, currency or share-basis
     mismatches, newer quarters or annual reports). A dossier "Currency check" comes first of all: confirm the
     presentation currency and appraise in it.
  2. *Recent inflection & disaggregation* (what drives the `Q4`–`Q0` move; segment, customer, or geographic
     concentration hidden inside consolidated Yahoo lines).
  3. *Long-horizon & governance gaps* (management/succession, insider incentives, capital allocation beyond ~5 years,
     M&A/name changes, and 15-year structural threats or runways such as AI, regulation, or industry supply cycles).
- **Strictly price-free until the reveal.** Yahoo is read **only through `dossier.py`** (it prints the live share
  count, splits and report dates and nothing priced). Never call `yfinance` yourself (`.info`, `fast_info`, quote
  pages all carry the price and market cap). Never search for share price, market cap, valuation multiples, P/E,
  analyst targets, consensus earnings or revenue forecasts (price-free, but they anchor the cases, and Dreman found
  59% of them off by 15% or more) or stock performance; phrase searches toward company releases and reports (for example,
  `<company> annual report 2026 results`). If `sp500.json` is more than 3 months old, make **one** search for the
  S&P 500's trailing P/E and dividend yield and update the file (see its `refresh` field).
- **Price-blind until the appraisal is written.** Before the reveal step, do not read `currentPrice`, `marketCap`,
  yields, `Value_*`, `Rank`, `MoS`, `IV*`, `beta`, `Momentum_6M`, the company pages or `full_analysis.csv`, nor the
  numbers in `data/intrinsic.parquet` (the retired AI value passes, kept on disk). Do not
  recall the stock's price from memory either; if you know it anyway, say so in the memo. After the reveal, **never
  edit the appraisal**. The reveal stores the appraisal's hash and refuses a changed appraisal; `--reappraise` is
  only for a deliberate new appraisal (new annual report, user's request), is recorded as `edited_after_reveal`,
  and the memo must say so.
- **All arithmetic goes through the scripts.** Do not compute an IRR or a probability in prose.
- **Accountable by construction** (Dec 12, 2026). Every reveal is appended to `output/analyses/ledger.jsonl` with the
  method version it was made under; never edit or delete that file. Only a verdict on the first blind appraisal is a
  blind result: one reached after `--reappraise` or `--regate` is shown as such everywhere and never described as
  blind. The method (bar, gates, engine) is not changed because of how many names pass it; a change is argued from
  first principles and recorded in `references/history-of-changes.md`.
- **Never re-run the pipeline** (`fq run`, `rank`, `report`, `fetch`, `grade` or `value`, `run.bat`, or `deploy.bat`),
  with one exception: the pipeline's missing research for a new WATCH or OUTPERFORM CANDIDATE, through
  `research.py` only, within the user's budget ("Pending research" below).
  `reveal.py` automatically fetches the latest live price in USD from Yahoo Finance (falling back to the stored parquet
  price if offline, or with `--stored-price`). If the price is still more than 7 days old, `reveal.py` warns you.
- Nothing here feeds Value, Quality, a rank, a list or the site. It is a private memo.
- **Missing pipeline output never blocks a verdict** (user, Dec 10, 2026). When the grade, a check or the AI value
  passes are absent (the dossier's "Pending" block), appraise on what is there (statements, outside view, own
  knowledge, the allowed searches) and give the verdict you believe, OUTPERFORM CANDIDATE included. Name each
  pending piece in the memo, what it would settle, and whether it could change the verdict. Only for a new WATCH or
  OUTPERFORM CANDIDATE may the gap be filled, and only by `research.py` ("Pending research" below).
- Use only the tickers the user names (confirm the list if it is ambiguous). The default set is `benchmark`; use
  `--set portfolio` (or `test`) when the user says so.

## Steps for each ticker (several tickers: one after another, then a ranked table)

All commands run from the project root.

1. **Dossier** (price-free): `uv run python .claude/skills/outperform-15y/scripts/dossier.py T1 T2 ...`
   Read the whole dossier (the full version, including both raw grading reports, is always saved to
   `output/analyses/.work/<T>_dossier.md`; stdout omits `Report_1`/`Report_2` when `Synthesis` exists and the two
   passes agreed within <0.5 points — pass `--full` to print them). It refuses a ticker that `screen.py --explain`
   showed within 24 h (its figures are priced); `--force` only on the user's explicit word. If a ticker is missing,
   check the exchange suffix. It reaches Yahoo for price-free facts (use `--offline` to skip). Besides the
   statements and research it carries:
   - **Data freshness**: splits, the share count now against the statements', and newer reports than the pipeline
     holds, each mismatch a **Flag**. Per-share starts use today's share count when a flag says the basis changed;
     say in `lens_notes` which stored figure you replaced and with what.
   - **Quarterly trajectory (`Q4`–`Q0`) & pipeline diagnostics**: five quarters of revenue, pretax, net income, unusual
     items and interest (to spot intra-year inflections hidden inside TTM), plus `Accounting_Standard`, `Inflation_Basis`
     (IAS 29), `Lease_Adjusted`, `CapEx_Estimated`, `TTM_Check_Gap`, `Shock_Gross_Margin`, and `Anomaly_Notes`, and
     structured summaries of all `earnings` and `book` check topics (`Headline`, `Tag`, `Why`).
   - **Outside view**: the Quality score and rank, the percentile on each Quality criterion within the scoring group,
     and base rates (P10 / P50 / P90) of per-share growth, ROIC and margins for the industry peers and for companies
     with a similar ROIC. The records span about 5 years, so they bound years 1–5, not 15.
1b. **Anonymous numbers** (Dec 12, 2026: the blind exits and growth tracked the hidden price, partial correlation
   about 0.5 over 176 appraisals, `history.py leak`; the model remembers famous names and their valuations). Before
   reading the named dossier's numbers in depth, run
   `uv run python .claude/skills/outperform-15y/scripts/dossier.py --anonymous T1 T2 ...`. It writes one numbers
   sheet per ticker to `output/analyses/.work/anon/<code>.md` (indices and ratios only: no name, size, dates or report
   text) and prints only the codes and paths. Hand **all the sheets of a batch to one fresh agent** (the Agent tool,
   general-purpose), giving it only the paths and this instruction: "Read only these files. For each, write
   `<code>_numbers.json` beside it as the sheet's 'Your task' says. Search nothing and read nothing else." Then, on the
   named dossier, start the earnings lens from those numbers: copy each into the appraisal as `anonymous_numbers`,
   adding `oe_ps0_usd_record` from the dossier's JSON (the start in USD is `start_index` / 100 x that figure). Move a
   number only for a reason the named evidence gives (a newer report, a segment, a governance fact, the cycle), and
   write each move in `lens_notes`. `returns.py check` prints the moves. If the agent says it recognised the company,
   note it in the memo.
1c. **Since the record** (Dec 14, 2026; required, blind like the rest). The pipeline's statements end at the dossier's
   "Newest period held"; Yahoo lags half-year reporters by months, so "nothing changed" on Yahoo proves nothing (Want
   Want's half-year, profit -40% and no interim dividend, and ANTA's EUR 1.5bn PUMA stake were both public and both
   missed). Make one search, phrased price-free, for what the company reported and did after that date, aimed first
   at the **exchange's own filing feed** (HKEXnews, TDnet or the company's IR page in Japanese, Saudi Exchange, Bursa,
   SGXNet, RNS, SEDAR+, Euronext; for example `<company> announcement results dividend acquisition 2026`): the latest
   results, the dividend declared (regular and special, per share, **and the period it is for**), capital actions
   (acquisitions, disposals, spin-offs and a subsidiary's listing at any stage, placements, a change in dividend
   policy), and a **change of management or control** (CEO, founder, controlling holder), argued against owner
   alignment in the business gate. When the dossier flags a period whose report "has probably been published", find
   it; if the first search does not, one more search (the filing feed by name) is allowed before saying it was not
   found. A dividend older than the latest results read is not "the latest declared" until a search confirms none
   came since. A fact from memory that moves a gate is either confirmed by a search or written as unconfirmed. Write it in the appraisal as `since_record`; `returns.py check` refuses an appraisal without
   it. **Materiality:** earnings more than 20% below the same period a year before, a dividend cut or skipped, or a
   capital action above 10% of equity (or of net cash) must move the start, the payout or the cases, or be argued in
   `lens_notes`; a "normal year" start never ignores it in silence. `payout` is read against the latest declared
   *regular* dividend, not the trailing yield (which carries specials and old rates).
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
   - **What to do with it: the `cycle` block** (Dec 15, 2026, after HCC; required when the block is shown).
     ```json
     "cycle": {"states_ps_usd": {"trough": 0.4, "normal": 2.9, "boom": 12.0},
               "years_in_15": {"trough": 3, "normal": 8, "boom": 4},
               "bear_years_in_15": {"trough": 5, "normal": 7, "boom": 3},
               "capacity_factor": 1.7, "capacity_source": "2026 guidance 13-14m t against a record average of ~8m t"}
     ```
     States are owner earnings per share at the **record's** capacity (start from the dossier's `cycle_suggested`
     and its tags); the years are how many of the next 15 you expect in each state (judge the frequency from the
     industry's history, not from the record's 5 years, which may sit in a boom); `capacity_factor` is today's
     capacity over the record's average (volume, fleet, plant), from the reports, found in the step 1c search.
     The start (`oe_ps0_usd`) is the mix: Σ state × years / 15 × capacity factor; booms count by their frequency.
     The median year and the check's normal margin are **not** a cyclical's start: they give the booms no weight.
     The bear starts at the `bear_years_in_15` mix, the P10 of 15-year averages (which still hold cycles), never
     the trough year held for 15 years. A shrinking end market goes in `g*`, not in the start. `returns.py check`
     warns when either start sits more than 15% from its mix; keep it only for a named fact the mix lacks.
     Growth is the through-cycle trend, never the recovery from a trough. The exit multiple is on through-cycle
     earnings (lower for a cyclical). Write the reasoning in `cycle_notes`.
3. **Gates.** Judge each one and write `pass` or `fail`, with one line of reason:
   - `forensic`: fail on any of these: a Data_Suspect that touches owner earnings; Beneish above −1.78 *with* a
     receivables or margin cause visible in the statements; Altman Z in distress together with a debt wall; FCF
     conversion below 0.6 over the record without a growth-inventory reason; net debt / EBIT above 6; a failed
     earnings check whose topics show that the earnings are *not real*. Read the dossier's "Earnings quality" block
     first: material charges booked as unusual in most years are operating costs (their average comes off the start;
     not a fail by itself); a pension deficit counts as debt; name any change in depreciation lives or inventory
     method that lifted recent earnings. A check that fails because consolidation
     *understates* the parent's earnings is not a forensic fail; it is a reason for the NAV lens. Use judgement where
     the numbers have an innocent cause (for example, accruals in a fast grower).
   - `business`: is the moat durable for 15 years? This covers AI and disruption, regulation, and dependence on one
     customer or one person. **Demand in 15 years:** a moat guards a share of demand, not demand itself. Name what
     could shrink demand for the product (a substitute technology, a change in how customers behave or spend,
     regulation), not only what could take share from the company, and say how plausible it is. If it is plausible,
     the bear case carries it in numbers (real decline in `g` from the years it bites, a lower exit), not only as a
     risk in prose; if it is the likely path, the base case does too. **Growth engines:** where the base case grows
     above the peers' P50 for more than 5 years, name the engines that carry it (products, markets, geographies,
     acquisitions at a proven ROIIC). A single product cycle caps `g6_10` and `g11_15` near the economy's rate.
     Weigh the **Long dividend record** (payment-level unbroken years, recession falls in
     2009/2020/2015, recent cuts) when present as a 15–20 year stress test. Is capital allocated per share? Look at the share count path, buybacks against
     dilution (buybacks that leave the count flat only offset stock pay; the "Earnings quality" block marks them),
     and acquisitions measured by ROIC excluding goodwill against ROIC.
     **Owner alignment** (Dec 12, 2026; `references/base-rates.md`): say who controls the company (founder-led, a
     first- or second-generation family, a later generation, a parent or the state, widely held) and their stake
     (the dossier's "Held by insiders", which also counts a parent's block); whether votes and cash flows are aligned
     (dual-class shares, pyramids, golden shares); and the related-party record. A founder or early-generation owner
     with a real stake and aligned votes is, on average, a tailwind (Fahlenbrach; Credit Suisse Family 1000); control
     with a wedge, especially where the law is weak, cuts the other way. It is never a pass or fail by itself: it
     moves capital allocation in the cases (payout, buyback, acquisitions), `p_ruin_15y` and `ruin_recovery`, and the
     memo names it.
     **Cash reaches the holder:** a business that does not grow is worth only what it pays out. Where the base case
     grows little (below about 3% a year real), the record must show the cash returned (dividends, or buybacks at
     sensible prices), not hoarded or spent on acquisitions below the cost of capital; otherwise fail, naming it.
     **Circle of competence:** fail only when *no* lens can be anchored. A loss-maker with no assets of note fails;
     so does a company with neither a normal year nor a NAV that can be estimated. The NAV lens is anchored when
     every step from reported book to the base NAV is a named bridge item from the book check (without a check:
     reported book itself). Name each item in the memo, with its
     source (statements, or the model's estimate).
   - `year10` (checked after step 4 with `returns.py check`), a **durability** gate, not a growth gate: on each
     governing lens, the base case per share in year 10 at least about **1.0x today's in real USD** (earnings power
     kept after inflation), and the bear case at least about **0.7x**. Growth is not required here: whether the
     price pays enough for the growth there is, or is not, is the reveal's question (at a 12% owner yield, earnings
     flat in real terms return about 15% a year). Do not inflate growth to pass; a flat business is a valid case.
     `check` prints pass, fail, or near (within 5% of the bar: your judgement, with the reason). The reveal
     recomputes it: a written pass on a computed fail is overridden to REJECT.
3b. **The outside view over 15 years** (before the cases; `references/base-rates.md`). Name the reference class
   (size, industry, ROIC level, country) and what it says: how often growth like the base case's lasts a decade, how
   ROIC fades, how often such a company survives 15 years. Say why this company departs from it, and by how much.
   The pipeline's base rates cover years 1–5; this covers the rest. Write it in `lens_notes`.
4. **Bear, base and bull cases** for each lens written (bear and bull read as the 10th and 90th percentiles, not the
   extremes).
   - **Earnings lens** (top-level `oe_ps0_usd` + `cases`):
     - `g1_5`, `g6_10`, `g11_15`: nominal growth of owner earnings per share in the **home currency**, % a year,
       including buybacks and dilution. Build it from volume × price × margin × share count, and test it against
       reinvestment rate × ROIIC: growth needs retained cash earning above the cost of capital. The engine caps
       nothing, so be the cap yourself. A sustained base above about 10% needs a stated runway.
     - `payout`: dividends / owner earnings.
     - `buyback` (optional, Dec 12, 2026): the share of owner earnings spent on repurchases. When given, `g*` is the
       growth of the business per share **before** buybacks, and the reveal retires shares at each year's price (the
       entry multiple drifting to the exit). So the accretion depends on the price, which you do not know: a cannibal
       bought cheaply shrinks faster. Without it, buybacks are folded into `g*` as before. Use it for any company whose
       record shows steady repurchases; base it on the record (the anonymous sheet's "Buybacks / OE").
     - **Funding**: `returns.py check` prints the return on new capital the growth needs, g / (1 − payout −
       buyback), against the record's `Incremental_ROIC` and `ROIC_Ex_Goodwill`. Growth that needs more than the
       record shows must name its source: pricing power, asset-light growth, negative working capital, or a runway.
     - `exit_multiple`: price / owner earnings in year 15. Use 10–12 for slow growers and at most 14–15 for durable,
       high-ROIC compounders; it is never higher because today's multiple looks high (you do not know it).
       `returns.py check` prints the multiple each case's years 11–15 justify, (1 − g/ROIC)(1 + g) / (9% − g) on
       the record's ROIC faded halfway to the median, and warns above 1.25x it or when `g11_15` reaches 9%. Argue the
       exit against that figure; a warned exit needs a named reason in `lens_notes`, or comes down.
     - A base `g1_5` whose **real** rate (nominal `g1_5` less home inflation) sits above the peers' P90 of real
       per-share growth (`peer_growth_p90_pct_real` in the dossier's JSON: pipeline US-terms nominal minus historical
       US inflation, R²-shrunk) needs a stated runway in `lens_notes`; so does a base that stays above the peers' P50
       for all 15 years.
     - Retained cash is the reveal's, not yours (Dec 14, 2026; method.md): owner earnings beyond payout, buyback and
       the reinvestment `g` needs pile up and part reaches the exit. Write `payout` and `buyback` as the record and
       the owner suggest; do not raise `payout` to stand in for cash kept. Growth is in percent (5 for 5%): rates all
       below 0.2 are refused as fractions.
     - Optional `surplus_cash_ps_usd` (earnings lens only; ignored on `nav` where cash is already inside NAV): excess
       cash per share beyond operating needs, haircut by management quality (the dossier suggests 50% when
       management ≥ 3.5, 0% below, 0 for lenders, holdings and `client_cash`, matching `intrinsic.py`). It compounds
       explicitly at the corporate cash yield (`CASH_YIELD_PCT` after `CASH_TAX`) into the year-15 exit on full
       `price`, with the operating entry multiple net of surplus (Dec 15, 2026, matching `portfolio-6y`'s `horizon.py`
       and the retained-cash rule so cash-heavy companies do not compound idle cash at their operating IRR); owner
       earnings must then exclude its interest. Set `0.0` (or omit) when cash is trapped or needed.
     - Start from the dossier's two normal years (the record's and the earnings check's). Say which one you use and
       why. The check's normal year is an AI estimate. Where the dossier also gives a through-cycle figure
       (`oe_ps0_usd_through_cycle`, after growth capex), the start is the step 2b `cycle` mix. "The lower of the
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
     - Start at the book check's going-concern NAV, or at reported book if there is no check. The bear case starts
       at the dossier's `nav_bear_ps0_usd_suggested` (Dec 14, 2026): going-concern NAV less the check's haircuts once
       more, never below its "if closed" figure and never above book. Without a check, reported book or lower, with
       the reason. "If closed" is a liquidation (for a bank, the run): the ruin case, not a survivor's bad decade, so
       it is the ruin recovery, not the bear start.
   - Optionally `oe_ps0_usd` or `nav_ps0_usd` per case, when the bear case should start lower.
   - **Ruin** (`p_ruin_15y`, `ruin_recovery_ps_usd`; Dec 12–13, 2026): the chance over 15 years that the holder
     loses the business (bankruptcy, expropriation, capital controls, a VIE or fraud, a take-private far below value),
     and the USD per share then recovered, from the assets, not the price: start from the dossier's
     `ruin_recovery_ps_usd_suggested` (the book check's "if closed" NAV when there is one; else 0.67x net current
     assets, else 0.33x tangible book) and use 0 for a VIE, fraud
     or expropriation; the reveal caps it at the price. (`ruin_recovery`, a share of the price, is the older form,
     kept for locked appraisals.) Start `p_ruin_15y` from the dossier's suggestion (`p_ruin_15y_suggested`: the
     balance sheet's credit grade plus a state risk) and move it for what the reports show. Give the reason in `risks`. The
     cases stay conditional on survival; only the simulation draws ruin, so P(beat) carries it.
   - Shared fields: `fx_drift_pct` (the dossier's relative-PPP suggestion, which uses recent inflation; for 15 years,
     usually halve it and keep it within ±2 for developed currencies unless there is a reason), `fx_drift_sd_pct`
     (the uncertainty of that 15-year average, points a year; the dossier suggests 0 for dollar statements, 1 for a
     calm currency, 2 otherwise; the simulation draws the drift from it), `wht_pct` (the dossier's statutory rate; when it flags incorporation against headquarters, the rate of the payer's tax residence, confirmed from the latest dividend announcement and named in `lens_notes`; once confirmed, record it in
     `incorporation.txt` as `; tax: <residence>`, which the candidates file's withholding then keys on)
     and `us_inflation_pct`. Payouts are fractions (0.6, not 60); rates are percent; `returns.py check` rejects
     values out of range.
5. **Write the appraisal** to `output/analyses/.work/<T>_appraisal.json`:
   ```json
   {"ticker": "T", "set": "benchmark", "written_at": "<ISO time>", "primary_lens": "both",
    "fx_drift_pct": 0.0, "fx_drift_sd_pct": 1.0, "wht_pct": 25, "us_inflation_pct": 3.6,
    "p_ruin_15y": 0.05, "ruin_recovery_ps_usd": 2.4,
    "oe_ps0_usd": 1.65,
    "cases": {"bear": {"g1_5": 0, "g6_10": 1, "g11_15": 1, "payout": 0.5, "buyback": 0.2, "exit_multiple": 9},
              "base": {"g1_5": 4, "g6_10": 3, "g11_15": 2.5, "payout": 0.4, "buyback": 0.2, "exit_multiple": 12},
              "bull": {"g1_5": 7, "g6_10": 5, "g11_15": 3, "payout": 0.3, "buyback": 0.2, "exit_multiple": 14}},
    "anonymous_numbers": {"code": "C1A2B3C4", "start_index": 100, "oe_ps0_usd_record": 1.65, "cases": {"...": "..."}},
    "nav": {"nav_ps0_usd": 27.3,
            "cases": {"bear": {"nav_ps0_usd": 19.3, "g1_5": 4, "g6_10": 4, "g11_15": 4, "payout": 0.017, "exit_multiple": 0.8},
                      "base": {"g1_5": 8, "g6_10": 7, "g11_15": 6, "payout": 0.012, "exit_multiple": 1.0},
                      "bull": {"g1_5": 12, "g6_10": 10, "g11_15": 8, "payout": 0.01, "exit_multiple": 1.2}}},
    "gates": {"forensic": "pass", "business": "pass", "year10": "pass"},
    "gate_notes": {"forensic": "...", "business": "...", "year10": "..."},
    "lens_notes": "why this primary lens; the source of each start figure",
    "cycle_notes": "step 2b: growth capex, where the cycle stands, capacity, the next 15 years, the start chosen",
    "since_record": {"latest_period": "2026-09-30", "source": "interim results announcement, Nov 2026",
                     "results": "revenue -10%, net profit -40% on the half a year before",
                     "dividend_declared": "no interim dividend (last year HK$0.02)",
                     "capital_actions": "none found", "effect": "start cut to ...; payout 0.6 from 0.75; why"},
    "thesis": "two or three sentences", "risks": ["...", "..."],
    "watch_signals": ["2-4: figure, threshold, and the reason it would mean (analytical error / deterioration)"]}
   ```
   `thesis`: plain words, no superlatives ("premier", "fortress", "category-killer"); its first sentence says what
   earns the return (growth, the payout, or the exit). `watch_signals`: the memo's "What would break the thesis",
   each a figure to look for in the next reports, with the threshold that breaks it and which of Fisher's reasons to
   sell it would be (the appraisal was wrong, or the business deteriorated), for example "gross margin below 38% two
   years running: deterioration"; the candidates file shows them. Each must be testable on the next report (half-year
   included): a figure with a direction (below, above, falls, rises) or an event (dividend cut or skipped); `check`
   refuses "operating margin (near 21%)". Leave out `nav` for an operating
   company. For a pure NAV appraisal, leave out `oe_ps0_usd` and `cases` and set
   `primary_lens` to `nav`. Then run
   `uv run python .claude/skills/outperform-15y/scripts/returns.py check output/analyses/.work/<T>_appraisal.json`
   and set the `year10` gate from what it prints. Edits are allowed up to this point, but not after step 6.
6. **Reveal**: `uv run python .claude/skills/outperform-15y/scripts/reveal.py T`. For each lens it prints the IRR
   table against the S&P 500, P(beat the bar) and P(beat at all), the maximum buy price, and the base IRR with the
   exit multiple scaled by 0.75, 1.5 and 2. Then it gives the verdict from the governing lens(es) and the pipeline's
   own AI values as a cross-check. Report the exit sensitivity: it shows whether the verdict rests on the exit
   assumption. It also prints:
   - **The growth the price asks for**: the constant growth at which the base case (its payout, buyback and exit
     kept) just clears the bar, and just matches the S&P 500. Set beside the appraisal's own growth, it says where
     the edge comes from: a business growing faster than the price assumes, or an exit above today's multiple.
   - **The shrunk P(beat)** (the winner's curse): picked from many noisy appraisals, the ones that look best are the
     ones whose noise ran most in their favour. The noise was measured from the stored reveals (the skill's value
     against the pipeline's AI passes) and frozen on Dec 13, 2026, when those passes were removed (`ledger.NOISE`). The base IRR's excess over the bar is pulled toward the
     cohort's by the share of the cohort's spread that is noise. Since Dec 15, 2026 **the verdict stands on the shrunk
     P(beat the bar)**, against a cohort frozen on Dec 14 (`ledger.COHORT`): at least 50% (`ledger.ODDS_MIN`). The
     maximum buy price is the most at which the shrunk P is still 50% and the bear clears its floor
     (`ledger.odds_max_price`); the memo gives the shrunk and unshrunk figures, and the candidates file shows both. The cross-check section (after the reveal, price known) shows:
   the peers' price / owner earnings and price / NAV today (P10 / P50 / P90) next to the exit multiples you
   chose blind; the Value score, ranks, site lists, and pipeline thematic flags (`Compounder`, `Asset_Play`, `Cannibal`,
   `Dislocation`) plus `BV/Price` and `NAV/Price`. If the cross-check is far from your base case, say so in the memo
   and why (starting OE, growth caps, horizon, lens, or newer facts); do not change the appraisal.
   The bar: base ≥ max(S&P base + 4, 10%) + the country's equity spread over the US (the riskier of the headquarters
   and the reporting economy, default spread x 1.5; method.md); bear ≥ max(S&P bear, 4%) + the same spread (the stock's P10 against the index's P10). P(beat) is measured against the base bar. A live price more than 25% from the stored one is
   flagged `split_suspected`: settle it before trusting the verdict.
   - **OUTPERFORM CANDIDATE**: the gates pass, the shrunk P(beat the bar) ≥ 50% and bear ≥ the floor (on the
     governing lens): more likely than not to clear the bar, after the winner's-curse correction.
   - **WATCH**: the business passes, but the price is above the maximum buy price. The memo gives that price.
   - **REJECT**: a gate failed. Name it.
7. **Memo**: write `output/analyses/<YYYY-MM-DD>_<T>.md` from the template below, then give a 3–5 line summary in
   the chat. Anything worked out after the reveal (another lens, other assumptions) goes in a section headed
   "After the reveal (not blind)" and never changes the verdict.

With several tickers, end with a table sorted by the shrunk P(beat the bar): ticker, verdict, base IRR, the bar,
difference from the S&P 500, P(beat the bar), shrunk, price / maximum buy price, blind record (first appraisal,
edited or re-gated), pending.

**Pending research** (user, Dec 12, 2026; budget EUR 22 in all since Dec 13, 2026 (EUR 3 + EUR 5 + EUR 4 + EUR 10), kept across runs). After step 7, for each ticker
of this batch whose verdict is WATCH or OUTPERFORM CANDIDATE, and for any current OUTPERFORM CANDIDATE whatever its
batch (Dec 14, 2026), whose dossier listed pending pipeline research
(the grade, the earnings check, or the book check where the NAV lens is asked for):
1. `uv run python .claude/skills/outperform-15y/scripts/research.py T1 T2 ...` (`--dry-run` first to see the
   estimate; `research.py status` shows the budget). For each ticker it runs `fq research`, which makes what is
   missing or due under a hard cap: what is left of the budget, at most $1.25 a company. It also records the cost
   read back from the pipeline's files in `output/analyses/.work/llm_budget.json`. REJECTs, names with nothing
   pending and WATCH names from earlier batches are refused. Once the budget is spent nothing runs; tell the user, and
   leave the pending pieces named in the memo.
2. When it has finished, appraise the company again on the new research, as a deliberate new appraisal:
   - the dossier;
   - fresh anonymous numbers (step 1b; the new grades and checks are on the sheet, and the agent has
     never seen the price);
   - the named appraisal, steps 2–5. Move from the anonymous numbers only for named evidence, as always.
   - `reveal.py T --reappraise --reason research`.
3. The first verdict stays on record (`first_reveal`, the ledger); the new one is marked "re-appraised on the
   pipeline's new research", never a blind first appraisal. Write a new memo (`<date>r_<T>.md`). Open it with both
   verdicts on one line (in place of the template's **Verdict** line), what the research said (grade, checks) and what moved because of
   it.
4. Run the research only after the batch's memos are written, never before an appraisal. Spending is the price of a
   second look at names that cleared the gates, not a way to rescue a REJECT.

**Re-price or re-appraise** (user, Dec 13, 2026). The appraisal forecasts the business; the price enters only at the
reveal. So:
- **A price move never reopens an appraisal**, however large. Re-price with `history.py refresh` (no LLM, the lock
  kept) **before each deploy**, so Agent's 15-year picks and the candidates file never show a stale price.
- **A new annual report**: re-appraise every OUTPERFORM CANDIDATE and every WATCH at price / max buy ≤ 1.5. Farther
  WATCH names and REJECTs are only re-priced. `history.py due` lists who is due (`new-report`; `overdue` when a
  report should have arrived and the fetch missed it; `method`) and each name's watch signals.
- **Between annual reports**, three triggers only: a **watch signal breached** (a half-year or quarterly report breaks
  one of the appraisal's own `watch_signals`, or the step 1c materiality rule), a **missed filing** (something public
  before the appraisal that it did not read), and a **method change** (`due` shows `method`):
  `history.py refresh` re-reveals the locked figures under the current engine. Rewrite an appraisal for a method
  change only when the change adds something the appraisal must now write (a new gate or field). Quarterly results in
  line with the thesis, time alone, and the verdicts of other names are not triggers.
- **Checks between reports** (Dec 14, 2026). `history.py due` shows `interim` when, by the report clock
  (`clock.py`: period end + 45 days), a period after the newest one the appraisal read has probably been published,
  and `since-record` for an OUTPERFORM CANDIDATE written before step 1c (once). For each: one search, as in step 1c,
  for what was reported and done (the filing feed first, one more search if it finds nothing); test every watch
  signal and the materiality rule against it. If one breaks: re-appraise (below) with `--reason signal`, or `--reason
  missed-filing` when the fact was public before the appraisal. If none breaks: `history.py checked T --read <newest
  period whose results were read> --source "<filing, date>" --dividend-period <period of the latest dividend>
  --note "<what was read, why nothing breaks>"`, which clears it up to that period; the card shows the last check.
  **Absence never clears:** when the results due were not found, record `--read <the period before them> --not-found`;
  the name stays due and its card says "unverified". A price move is still never a trigger.
- **How**: `history.py calibrate` first (the old forecast is scored against the new report before it is replaced);
  then the dossier, fresh anonymous numbers (step 1b: the agent has never seen the price), steps 2–5, and
  `reveal.py T --reappraise --reason new-report` (or `--reason signal`). The memo is `<date>r_<T>.md` and opens with
  both verdicts on one line and what the report changed.
- **A re-appraisal may promote** a WATCH to OUTPERFORM CANDIDATE, but it is never blind: it is shown everywhere as
  "re-appraised on new report" (or "on a breached watch signal"), and the first verdict stays on record.

**History** (after every run, one ticker or many):
- `uv run python .claude/skills/outperform-15y/scripts/history.py sync` rebuilds `output/analyses/history.json`,
  `summary.md` and `outperform_candidates.md` from the reveals. That file holds ten: every OUTPERFORM CANDIDATE,
  ordered by the shrunk P(beat the bar), then the WATCH names nearest their maximum buy price (price / max buy, lowest
  first). It opens with two lines: how many candidates stand on a first blind appraisal, and the range of the shrunk
  P. Then a summary table (ticker linked to its card below, company, blind record, country of incorporation, market
  cap, net cash or debt as % of the cap, dividend yield, statutory withholding, price / max buy, headroom to the max
  buy, bear IRR over its floor, the base IRR with the exit × 0.75 against the bar, shrunk P). Each card gives the
  thesis, a short lens note, the forensic and business gates, the Year-10 gate as the reveal computed it, the risks,
  the watch signals and the pending research; the full reasoning stays in the memo. When a
  company enters the ten, add its country of incorporation to `incorporation.txt` (Yahoo keeps only the HQ).
- `history.py refresh [--exclude T ...]` re-reveals prior OUTPERFORM CANDIDATE and WATCH tickers at today's price,
  each on its own set; never re-appraises, never touches REJECTs. A flip marked "split suspected" is not a promotion
  until the per-share figures are checked. `--regate` also re-reveals each REJECT held back only by a Year-10 fail
  written before the durability gate (Dec 11, 2026), recomputing that gate from the same locked figures (`reveal.py
  --regate`; the appraisal is not edited and its verdict is marked "re-gated").
- `history.py checked T --read YYYY-MM-DD --source "..." --note "..." [--dividend-period YYYY-MM-DD
  [--no-dividend-since]] [--not-found]` records a check between reports that found nothing breaking, or a search that
  did not find the results due (`output/analyses/.work/interim_checks.json`).
- `history.py report --batch T1 T2 ...` prints the new batch beside every active OUTPERFORM CANDIDATE.
- `history.py ledger [--backfill]` summarises the append-only ledger: how many candidates stand on their first blind
  appraisal under the current method version. `history.py leak [--only anonymous|named]` measures whether the blind
  numbers track the hidden price (near 0 is blind). `history.py calibrate` sets the owner earnings (or NAV) per
  share reported since each reveal against the bear–bull band it predicted (about 80% should fall inside). It judges
  the forecasts of the business, never the share price.

## Memo template
```
# <Name> (<T>): 15-year hold against the S&P 500, <date>
**Verdict:** <verdict>. P(beat the bar) <x%> (shrunk <y%>); base <IRR> vs bar <IRR> (S&P <IRR>). Max buy price $<p> (price $<q>, <date>).
**Blind record:** <first appraisal | edited after reveal | re-gated>; method version <v>; anonymous numbers <code> (<recognised or not>).
**Pending:** <each missing piece of pipeline output and what it would settle; "none" when complete>

## Thesis
## Gates (forensic, business, Year-10), one paragraph each with the figures used
Demand in 15 years: <the substitute, how plausible, and where it sits in the cases>
Owner alignment: <who controls, the stake, aligned or a wedge, related parties; where it sits in the cases>
## Since the record (latest period read, results, dividend declared, capital actions, and what each moved)
## Lens chosen and why (and the source of each start figure: statements or AI estimate)
## Outside view over 15 years (the reference class, its base rates, why this company departs from them)
## From the anonymous numbers to these (each move and the named evidence behind it)
## Cycle and growth capex (when the dossier shows the block): where the cycle stands, the next 15 years, the start chosen
## Year-10 bridge: owner earnings per share (volume × price × margin × shares, ROIIC check) and/or NAV per share (ROE × retention, buybacks, named bridge items)
## Assumptions (the appraisal's tables) and why
## Returns (per lens: table, probabilities and the shrunk one, max buy price, exit sensitivity, the growth the price asks for; ruin and its reason)
## Cross-check with the pipeline (where this analysis relies on it, and where it extends or differs: peers' multiples today against the exit chosen; Value rank, lists and thematic flags; what complementary evidence filled pipeline gaps)
## What would break the thesis (the 2–4 signals to re-check each annual report: figure, threshold, error or deterioration)
## After the reveal (not blind), only if anything was worked out after the price was seen
```
