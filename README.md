# Turning over the Rocks: a global equity screening pipeline

A batch pipeline that ranks 10k+ listed companies in about 70 countries on value and
quality. It applies the same written rules to every company and notes the figures it had to repair.

> **Not financial advice.** The rankings are a starting point for reading a company's reports, not a
> recommendation to buy or sell. See [Data source and terms](#data-source-and-terms).

**[Read the architecture →](ARCHITECTURE.md)**

## Contents

- [What it does](#what-it-does)
- [Key figures](#key-figures)
- [Architecture at a glance](#architecture-at-a-glance)
- [System highlights](#system-highlights)
- [Agent skills](#agent-skills)
- [Quickstart](#quickstart)
- [Repository map](#repository-map)
- [Data source and terms](#data-source-and-terms)
- [License](#license)

## What it does

Each company gets two scores:

- **Value:** what one share earns for its owner today in a normal year, no growth assumed (*owner earnings*:
  cash profit after the investment needed to keep the business as it is), before interest, against the price of
  the business (market cap plus debt, less spare cash), so debt and cash do not change the rank. Each company
  page leads with the same earnings after interest, over the share price.
- **Quality:** how much the business earns on the capital it uses, how steadily, and whether each share keeps
  growing.

Both are plain arithmetic, with no model inside. Profitable operating companies are ranked against each other;
banks, insurers, holdings, REITs and utilities are scored against their own kind. Thirteen lists then pick out
companies worth a closer look, and an LLM grades those companies' moat and management. The grade only folds a
list's weaker members away; it never changes a score. A
frozen forward test tracks month by month whether the lists beat the market. The output is a static website
with one page per company.

![Value vs Quality map of the ranked universe](docs/img/map.png)

<details>
<summary>More screenshots: a company page, the universe's distributions</summary>

![Company page: score drivers, context tiles and a per-share earnings chart](docs/img/company.png)

![Distributions of five measures across the universe](docs/img/distributions.png)

</details>

## Key figures

| | |
|---|---|
| Companies scored | 12k+, from a benchmark of 12.6k+ tickers drawn from 50+ index and market lists |
| Markets | about 70 countries; statements read in their reporting currency, returns compared in US terms |
| Data | about 560 raw columns per company and about 950 in the ranked table, in parquet |
| Code | about 17,600 lines of Python in `src/` (plus ~9,700 across the three skills) and 800+ offline tests (588 pipeline, 219 skills) |
| LLM cost | about $0.10 a graded company (two passes, one when the first fails); about 1,200 graded; checks of the numbers about $0.02 each, about 2,600 made; recorded per company |

## Architecture at a glance

Everything runs on one machine. Only three things cross its boundary: requests to Yahoo, company pages sent to
Gemini for grading, and the static site uploaded by hand.

```mermaid
flowchart TB
    OP(["Operator"]) -->|"commands"| FQ
    subgraph M["Operator's machine"]
        direction LR
        FQ["<b>fq pipeline</b><br/>Python · uv"] <--> ST[("Local stores<br/>parquet + JSON")]
    end
    FQ ---->|"statements, prices"| Y(["Yahoo Finance"])
    FQ ---->|"statements → grades"| G(["Gemini API"])
    FQ ---->|"static HTML"| CF(["Cloudflare Pages<br/>behind Access"])
    R(["Invited readers"]) --> CF

    classDef ext fill:#fef3c7,stroke:#b45309,color:#4a2a04
    classDef pure fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4d
    classDef store fill:#e5e7eb,stroke:#374151,color:#111827
    classDef person fill:#ede9fe,stroke:#6d28d9,color:#2e1065
    class Y,G,CF ext
    class FQ pure
    class ST store
    class OP,R person
    style M stroke-dasharray:6 4,stroke-width:2px
```

The full design is in [ARCHITECTURE.md](ARCHITECTURE.md): the [data flow](ARCHITECTURE.md#data-flow),
[one run step by step](ARCHITECTURE.md#one-run-step-by-step), the [data model](ARCHITECTURE.md#data-model), the
[layers](ARCHITECTURE.md#layers), [trade-offs](ARCHITECTURE.md#trade-offs) and
[failure modes](ARCHITECTURE.md#failure-modes).

## System highlights

- **One boundary, three interfaces.** The operator's machine is the only trust boundary. Three interfaces cross
  it: statements and prices from Yahoo, page text to Gemini, and the static site to Cloudflare.
  [System context →](ARCHITECTURE.md#system-context)
- **A separate scoring core.** Scoring is a fixed sequence of functions that read the cache and local reference
  files and write nothing. It may not import the network, the site or the LLM, and a test checks those import
  rules. [Layers →](ARCHITECTURE.md#layers)
- **Repeatable results.** The same inputs give the same scores. Each run's scores carry a hash of the scoring
  code, and dated copies of the raw cache let any past date be rescored with the current method.
  [Quality attributes →](ARCHITECTURE.md#quality-attributes)
- **Bounded use of outside services.** A company is fetched only when a report is due or its data is old, within a
  per-run budget. Grades are cached on a prompt hash, capped per run and costed before they run.
  [One run →](ARCHITECTURE.md#one-run-step-by-step) · [LLM boundary →](ARCHITECTURE.md#the-llm-boundary)
- **Partial failure keeps the output.** Writes are atomic and the cache schema is checked on load. Grading and the
  forward test run apart from the rest, so if either fails, the site still builds.
  [Failure modes →](ARCHITECTURE.md#failure-modes)
- **Data checks at the input.** Unit errors and implausible twelve-month figures are tested, blanked or noted per
  company, and companies with doubtful data are kept off the lists. [Data flow →](ARCHITECTURE.md#data-flow)
- **Evaluation fixed in advance.** The forward test is frozen when it starts and only ever appended to.
  [Data model →](ARCHITECTURE.md#data-model)
- **Configuration as data.** Index lists, business-model overrides and exclusions are text files. Criteria and
  weights are named settings.
- **Index constituent auditing with Scrapy.** An opt-in Scrapy spider (`uv run fq indices`, `src/fq/crawlers.py`)
  crawls public index constituent tables (S&P 500, DAX 40, EURO STOXX 50, FTSE 100, IBEX 35, OMXS30) with
  rate-limit throttling and retries, validates HTML table headers and expected constituent row-count bounds,
  normalises symbols to Yahoo Finance tickers, and reports constituent additions and removals against `src/fq/lists/`.
- **Three agent skills on top of the pipeline.** They screen, appraise and trade from the pipeline's stored output.
  [Agent skills →](#agent-skills)
- **Built by one person with an AI coding agent,** under written rules, the key ones enforced by tests.
  [How it is developed →](ARCHITECTURE.md#how-the-project-is-developed)

## Agent skills

Three agent skills in [`.claude/skills/`](.claude/skills/) take over where the pipeline stops. The pipeline ranks
and grades; the skills ask one narrower question each and hand their result to the next.

```mermaid
flowchart LR
    P["<b>fq pipeline</b><br/>statements, metrics,<br/>grades, checks"] --> S["<b>screen-outperform</b><br/>which names to appraise"]
    P --> O["<b>outperform-15y</b><br/>price-blind 15-year appraisal"]
    P -->|"tickers, sector,<br/>country, FX"| F["<b>portfolio-6y</b><br/>trades for a held portfolio"]
    S -->|"shuffled tickers only<br/>(+24h explain firewall)"| O
    O -.->|"appraised list &<br/>calibration"| S
    O -.->|"fq research (grades/checks)<br/>+ Agent's 15y picks tab"| P
    O -->|"locked appraisals,<br/>returns engine, S&P model"| F
```

| Skill | Question | Output |
|---|---|---|
| [`screen-outperform`](.claude/skills/screen-outperform/SKILL.md) | Which names are most likely to pass the appraisal? It uses price-aware measures (owner yield, NAV against price) to pick them. | A shuffled list of tickers, no figures. |
| [`outperform-15y`](.claude/skills/outperform-15y/SKILL.md) | Bought today and held 15 years, does this company beat the S&P 500 by 4 points a year? It writes bear, base and bull cases on owner earnings or NAV per share without seeing the price, then reveals the price. | IRRs, the probability of beating the bar, a maximum buy price and a verdict (OUTPERFORM CANDIDATE, WATCH, REJECT), locked in a ledger. |
| [`portfolio-6y`](.claude/skills/portfolio-6y/SKILL.md) | Which trades today most raise a portfolio's 6-year return after the owner's tax and fees? It cuts the locked 15-year appraisals to 6 years and simulates the portfolio as a whole. | Three options (A: any appraised name or an index fund; B: only add to holdings; C: lower the portfolio's bad case), each with 2 sales and at most 2 buys, every order tied to a written rule. |

How they cooperate:
- **The price stays out of the appraisal.** The screen sees prices; the appraiser does not. Only ticker symbols
  cross between them, shuffled. When the screen is asked to explain its picks (showing their price-aware figures),
  a firewall in the code refuses to appraise those tickers for 24 hours, so the appraiser cannot have seen them.
  `screen-outperform` reads `output/analyses/history.json` to exclude already-appraised tickers and to run `--calibrate`.
- **15-year businesses, 6-year portfolio decisions.** `outperform-15y` is single-stock, tax-agnostic and filters for
  15-year durability; `portfolio-6y` slices the same locked engine at year 6 and layers on the owner's tax, fees,
  and cross-holding correlations, reading sector, country and reporting-currency metadata directly from the pipeline's
  ranked parquet. Both `outperform-15y` and `portfolio-6y` fetch live quotes from Yahoo Finance when run online.
- **One writer per record.** Only `outperform-15y` writes appraisals. `portfolio-6y` reads them as locked and never
  pays for a new one; a holding without an appraisal stops its run.
- **Scores and ranks stay untouched, with two controlled back-channels.** No skill ever changes a Value score, a
  Quality score or a `Rank`. Two bounded links do flow back to the pipeline: `outperform-15y` can invoke `fq research`
  (under a capped budget) to populate missing grades and checks for qualifying `WATCH` / `OUTPERFORM CANDIDATE` names,
  and the static site reads `outperform-15y`'s `history.json` (`src/fq/report/agent_picks.py`) to display the
  *Agent's 15-year picks* list.
- **Private data stays local.** Holdings, tax rates and advice live in gitignored files.

## Quickstart

Requires Python 3.11+ and [uv](https://docs.astral.sh/uv/).

```
uv sync                                  # install
uv run fq run -u test --open             # 8 large caps: fetch, rank, build the site, open it
uv run fq run -u "AAPL,MSFT,SAP.DE"      # any Yahoo tickers
uv run fq run -u benchmark               # the full benchmark (hours on the first run)
uv run fq indices                        # crawl public index tables (Scrapy) and diff against lists/
uv run pytest                            # tests (no network)
uv run pytest .claude/skills  # the three skills' tests (no network)
```

For a price-blind 15-year appraisal of specific tickers from the stored benchmark cache (via the `outperform-15y` skill):

```
uv run python .claude/skills/outperform-15y/scripts/dossier.py MSFT KLAC          # step 1: price-free dossier
uv run python .claude/skills/outperform-15y/scripts/returns.py check <appraisal>  # check Year-10 gate (blind)
uv run python .claude/skills/outperform-15y/scripts/reveal.py MSFT                # step 2: reveal live price & IRRs
```

The grade needs `GEMINI_API_KEY` in the environment and is skipped without it. Every command and option:
`uv run fq --help`.

## Repository map

| Path | What it holds |
|---|---|
| `src/fq/fetch.py`, `refresh.py`, `fx.py`, `health.py` | Download, refresh planning, exchange rates, cache checks |
| `src/fq/metrics/` | The measurement pipeline, one module per step |
| `src/fq/filters.py`, `ranking.py` | Scope filters; percentile scores and ranks |
| `src/fq/report/` | The site: list screens, charts, templates |
| `src/fq/grading.py`, `prompts/` | The LLM grade and its prompts |
| `src/fq/forward.py`, `evaluate.py` | Forward test; snapshot evaluation |
| `src/fq/pipeline.py`, `cli.py` | The run as plain functions; the command line |
| `src/fq/crawlers.py` | Auxiliary, opt-in Scrapy spider auditing public index constituent tables against `lists/` |
| `src/fq/lists/` | Index lists, business-model overrides, exclusions (text, not code) |
| `tests/` | Tests on synthetic data |
| `.claude/skills/screen-outperform/` | Picks the next tickers to appraise; hands over symbols only |
| `.claude/skills/outperform-15y/` | Price-blind 15-year appraisal (`SKILL.md`, `references/method.md`, scripts, tests) |
| `.claude/skills/portfolio-6y/` | 6-year after-tax trades for a held portfolio (`SKILL.md`, `references/playbook.md`, scripts, tests) |
| `docs/img/` | The screenshots above |

## Data source and terms

- Market data is downloaded at run time through the open-source [`yfinance`](https://github.com/ranaroussi/yfinance)
  library. Neither that library nor this project is affiliated with or endorsed by Yahoo. Yahoo and Yahoo Finance
  are trademarks of their owner.
- **This repository contains no Yahoo data.** The cache, the site and the logs are excluded from git. Whoever runs
  the code downloads the data and is responsible for following Yahoo's terms of use.
- The site I build is for personal research and is shared privately behind access control. It is not a public data
  service, and the bulk CSV is never uploaded.
- The index lists are ticker symbols compiled from public sources, with no affiliation to the index providers.
- The grade is written by a third-party LLM (Google Gemini) from each company's description and statements, without its price.
- **Nothing here is investment advice.** Figures may contain errors from the source or from processing.

## License

Copyright (c) 2026 JAlvarezRomario. All rights reserved. Published for viewing only; see [LICENSE](LICENSE).
