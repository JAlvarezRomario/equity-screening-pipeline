# Architecture

A batch data pipeline that turns the financial statements of 11k+ companies into comparable scores, a static
website and a forward test. It runs on one machine. This document covers the design and the
reasons for it. The docstrings are the source of truth for each function.

## Contents

- [Summary](#summary)
- [System context](#system-context)
- [Data flow](#data-flow)
- [One run, step by step](#one-run-step-by-step)
- [Data model](#data-model)
- [Layers](#layers)
- [The LLM boundary](#the-llm-boundary)
- [Agent skills (decision layer)](#agent-skills-decision-layer)
- [Quality attributes](#quality-attributes)
- [Trade-offs](#trade-offs)
- [Failure modes](#failure-modes)
- [Operations and testing](#operations-and-testing)
- [How the project is developed](#how-the-project-is-developed)

## Summary

The design rests on three choices:

1. **The scores are deterministic and auditable; AI stays at the edge.** Every score is arithmetic on reported
   figures. AI judgements (a moat and management grade, checks of the numbers, estimates of net assets and of value per
   share) decide which companies the lists show and order three of them, but never enter a score or rank, and a test
   fails if the scoring code imports the LLM.
2. **The pipeline is incremental and fault tolerant.** A planner fetches a company only when a report is due, its data is
   incomplete or more than 90 days old, within a per-run budget. Writes are atomic, and an optional stage that fails never blocks the site.
3. **Evaluation is fixed in advance.** Each run's scores are tagged with a hash of the scoring code, and a
   frozen, append-only forward test measures the lists against the market each month.

| Scale (Dec 2026) | |
|---|---|
| Benchmark | 12.6k+ tickers from 50+ index and market lists, about 70 countries |
| Raw cache | 12.6k+ companies × about 560 columns (under 60 MB of parquet) |
| Ranked table | 12.2k+ companies × about 950 columns |
| Code | about 17,600 lines of Python in `src/` (plus ~9,700 across the three skills), and 800+ offline tests (588 pipeline, 219 skills) |
| LLM spend so far | about $190+: 1,200 graded companies, 2,600 checks of the numbers, 147 retired value estimates |

## System context

**Everything runs on the operator's machine, which is the trust boundary (dashed). Only three things leave it:** requests to Yahoo, company pages sent
to Gemini, and the static site uploaded to Cloudflare.

```mermaid
flowchart TB
    OP(["Operator"]) -->|"commands"| FQ
    SCH(["Windows scheduler"]) -->|"monthly: prices,<br/>forward mark"| FQ
    subgraph M["Operator's machine"]
        direction LR
        FQ["<b>fq pipeline</b><br/>Python 3.11 · uv"] <--> ST[("Local stores<br/>parquet + JSON<br/>never committed")]
    end
    FQ ---->|"HTTPS pull:<br/>statements, prices"| Y(["Yahoo Finance<br/>via yfinance"])
    FQ ---->|"statements out,<br/>grades back"| G(["Google Gemini API"])
    FQ ---->|"by hand:<br/>static HTML, no CSV"| CF(["Cloudflare Pages<br/>behind Access"])
    R(["Invited readers"]) -->|"email one-time code"| CF

    classDef ext fill:#fef3c7,stroke:#b45309,color:#4a2a04
    classDef pure fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4d
    classDef store fill:#e5e7eb,stroke:#374151,color:#111827
    classDef person fill:#ede9fe,stroke:#6d28d9,color:#2e1065
    class Y,G,CF ext
    class FQ pure
    class ST store
    class OP,SCH,R person
    style M stroke-dasharray:6 4,stroke-width:2px
```

- No secret is stored in the repo: `GEMINI_API_KEY` comes from the environment.
- Private inputs (`portfolio.txt`, `settings.local.json`) and every store (`data/`, `output/`, `logs/`) are gitignored.
- The three agent skills (`.claude/skills/`) run inside the same operator's-machine trust boundary; when run online, `outperform-15y` and `portfolio-6y` also pull live quotes from Yahoo Finance and perform targeted web searches for filings newer than the cache.
- The bulk CSV is built locally but never deployed. Yahoo's text is untrusted, so Jinja2 autoescape stays on.

[Back to contents](#contents)

## Data flow

**Data moves one way, from source to published page.** Each store is labelled with its format, grain and write
pattern.

```mermaid
flowchart TB
    Y(["Yahoo Finance"]) -->|"statements · quotes"| F["<code>fetch</code><br/>planner + download"]
    F -->|"upsert, atomic"| RAW[("<code>raw.parquet</code><br/>1 row / ticker · ~560 cols")]
    RAW --> CORE["<code>metrics</code> → <code>filters</code> → <code>ranking</code><br/>pure functions"]
    RAW -->|"copy per run date"| RA[("<code>snapshots/raw/</code><br/>dated archive")]
    CORE -->|"overwrite"| RK[("<code>ranked_‹label›.parquet</code><br/>1 row / ticker · ~950 cols")]
    CORE -->|"one per run date"| SN[("<code>snapshots/</code><br/>scores + method hash")]
    RK --> HL["<code>highlights</code><br/>the 13 lists"]
    HL --> GR["<code>grading</code>"]
    GR <-->|"only when due<br/>or via fq research"| GM(["Gemini"])
    GR -->|"upsert"| GD[("<code>grades</code> · <code>checks</code><br/>parquet, 1 row / ticker (and kind)")]
    GD -->|"orders the lists,<br/>never the scores"| HL
    HL -->|"frozen once"| FW["<code>forward</code>"]
    Y -->|"month-end prices"| FW
    FW -->|"append-only"| LG[("<code>forward/</code><br/>cohort + ledger")]
    HL --> SITE["<code>report</code><br/>Jinja2 + Plotly"]
    AP[("<code>analyses/history.json</code><br/>from outperform-15y")] -.->|"Agent's 15y picks tab"| SITE
    LG --> SITE
    SITE --> OUT[("<code>output/benchmark/</code><br/>static HTML")]
    SN --> EV["<code>evaluate</code>"]
    RA -->|"rescore with today's method"| EV

    classDef pure fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4d
    classDef ext fill:#fef3c7,stroke:#b45309,color:#4a2a04
    classDef store fill:#e5e7eb,stroke:#374151,color:#111827
    class CORE,HL,EV pure
    class Y,GM,F,GR,FW ext
    class RAW,RA,RK,SN,GD,LG,OUT,AP store
```

Blue boxes read local files and write nothing, amber boxes reach outside the machine, grey cylinders are stored
data, and the site builder (uncoloured) only writes local files. The metric core is a fixed sequence of steps, each writing named columns that later steps read
(`uv run python -m fq.columns` generates the column catalogue):

| Step | What it does |
|---|---|
| `cleaning` | blanks unit errors and unconfirmed TTM anomalies (audited annual figures are only noted, never blanked) |
| `capital` | leases, enterprise value, book value, the shareholders' base |
| `flows` | owner earnings (cash profit after the investment that keeps the business as it is), ROIC, acquisitions, dividends |
| `inflation` | drops unrestated years in high-inflation reporters |
| `normalise` | normal-year earnings power, growth profiles |
| `quality` | ROIC level, trend and stability; leverage; per-share growth; share reduction |
| `valuation` | the Value inputs (owner yield on a normal year) |
| `flags` | suspect-data and model-review flags that keep a company off every list |

Each criterion is a percentile against the benchmark's companies of the same group: profitable operating companies
against each other (the rankings), and banks, insurers, holdings, REITs and utilities each against their own kind
(`ranking.score_group`), so a company's score does not depend on which run it is in. Each criterion is a named entry in
`settings.py`, and its input is computed in the matching `metrics/` step.

[Back to contents](#contents)

## One run, step by step

**A run does only the work that is due, and every optional stage can fail without losing the site.** This is
`fq run -u benchmark`, as implemented in `pipeline.py`:

```mermaid
%%{init: {'sequence': {'actorMargin': 24, 'width': 110, 'mirrorActors': false, 'messageFontSize': 15, 'noteFontSize': 14, 'actorFontSize': 15}}}%%
sequenceDiagram
    autonumber
    actor Op as Operator
    participant P as pipeline
    participant Y as Yahoo
    participant D as stores
    participant C as core
    participant F as forward
    participant S as site
    participant G as grading
    participant Gm as Gemini
    Op->>P: fq run -u benchmark
    P->>D: load cache, check schema
    Note over P: refresh.plan: due companies<br/>and why, at most 60
    loop each due company, 3 threads
        P->>Y: full fetch
    end
    P->>Y: batch price refresh (> 7 days old)
    P->>D: raw.parquet (temp file + rename)
    P->>C: metrics → filters → ranking
    C-->>P: ranked table
    P->>D: ranked, snapshot, raw archive
    P->>F: month-end marks
    F->>Y: total-return prices
    Note over F: on error: logged,<br/>the run goes on
    P->>S: build site
    Note over S: unchanged pages<br/>skipped
    opt benchmark, online, API key set
        P->>G: grade due (at most 60)
        G->>Gm: grade: 2 passes + synthesis
        G->>Gm: check of the numbers or the book
        G->>D: grades, checks
        P->>S: rebuild changed pages
    end
    P->>D: published lists
```

**When a company is re-fetched** (`refresh.reason`; otherwise it only gets a price refresh):

| Reason, in priority order | Trigger |
|---|---|
| new | not in the cache (the run's own new tickers bypass the budget) |
| earnings passed | an earnings date passed since the last fetch, plus 2 days |
| annual due | last fiscal year end + 1 year + 90 days |
| quarter due | last quarter end + 3 months + 45 days |
| new fields | the fetched field set changed since (`FIELDS_VERSION`) |
| incomplete | TTM or a critical line missing, retried after 7 days |
| old | older than 90 days |

Download and ranking can also run apart: `fq fetch --max-fetch 0` as often as needed, then `fq run --offline`.
Every command and option: `uv run fq --help`.

[Back to contents](#contents)

## Data model

**Ten datasets. Four are protected:** the grades, the checks and the value estimates, which cost money to rebuild,
and the forward test, which cannot be re-run once Yahoo drops a delisted company.

```mermaid
erDiagram
    RAW ||--o| RANKED : "measured, filtered, ranked"
    RAW ||--o{ RAW_ARCHIVE : "copied per run date"
    RANKED ||--o{ SNAPSHOT : "scores per run date"
    RANKED ||--o| GRADE : "listed companies graded"
    RANKED ||--o{ CHECK : "earnings or book checked"
    RANKED ||--o| VALUE : "value per share estimated"
    GRADE ||--o| GRADE_GATE : "frozen with the cohort"
    COHORT }o--o{ LEDGER : "joined on Ticker"
    RAW {
        string Ticker PK
        datetime Fetched_At
        string Fields_Version
        datetime PeriodEnd_TTM
        string TTM_Source "provenance"
    }
    RANKED {
        string Ticker PK
        string Business_Model
        float Owner_Yield
        float Value_Score
        float Quality_Score
        int Rank
    }
    RAW_ARCHIVE {
        date Run_Date PK "file name"
        string Ticker PK
        bool In_Benchmark "point in time"
    }
    SNAPSHOT {
        date Run_Date PK "file name"
        string Ticker PK
        string Method "code fingerprint"
        float Value_Score
        float Quality_Score
    }
    GRADE {
        string Ticker PK
        float Moat
        float Management
        string Prompt_Hash
        float Cost_USD
        datetime Graded_At
    }
    CHECK {
        string Ticker PK
        string Kind PK "earnings or book"
        bool Pass
        float NAV_Base "book check only"
        string Check_Hash
    }
    VALUE {
        string Ticker PK
        string Data_1 "appraiser's assumptions"
        string Data_2 "sceptic's assumptions"
        string Value_Hash
    }
    GRADE_GATE {
        string Ticker PK
        bool Passes
    }
    COHORT {
        string List PK
        string Ticker PK
        int Position
        date Start
        string Method
    }
    LEDGER {
        date Date PK "month-end"
        string Ticker PK
        float Return "USD, with dividends"
        float Price_Return "USD, price only (since Nov 2026)"
        bool Stale "held at last price"
    }
```

| Dataset | Path | Size (Dec 2026) | Written | Kept |
|---|---|---|---|---|
| RAW | `data/raw.parquet` | 12.6k+ rows | upsert per fetch, atomic | rebuilt only when `SCHEMA_VERSION` changes |
| RANKED | `data/ranked_<label>.parquet` | 12.2k+ rows | overwritten every rank | derived, rebuildable |
| RAW_ARCHIVE | `data/snapshots/raw/<date>.parquet` | one file per date | one per run day | kept, so old dates can be rescored |
| SNAPSHOT | `data/snapshots/<label>_<date>.parquet` | one file per date | one per day; a same-day run replaces it | kept |
| GRADE | `data/grades.parquet` | about 1,200 rows | upsert when due (or via `fq research`), saved per company | kept: costly to rebuild |
| CHECK | `data/checks.parquet` | about 2,600 rows (ticker, kind) | upsert when due (or via `fq research`) | kept: costly to rebuild |
| VALUE | `data/intrinsic.parquet` | about 147 rows | none since Dec 13, 2026 (the value passes were removed; nothing reads it) | kept: paid for |
| GRADE_GATE, CHECK_GATE, COHORT | `data/forward/` | one row per member | frozen once, Dec 30, 2026 | **never deleted** |
| LEDGER | `data/forward/ledger.parquet` | one row per holding and month | appended each month-end | **never deleted** |

Periods are relative (`TTM`, `Y0` = latest annual report, `Y1`, ...); real dates live in `PeriodEnd_<period>`. No
calendar year appears in code or column names.

[Back to contents](#contents)

## Layers

**The scoring core imports only the foundations, and a test enforces it.** An arrow means "imports".

```mermaid
flowchart TB
    CLI["<code>cli.py</code><br/>options and prompts"] --> PL["<code>pipeline.py</code><br/>the run as plain functions"]
    PL --> NET["<b>Downloads</b><br/><code>fetch</code> · <code>refresh</code> · <code>health</code>"]
    PL --> SITE["<b>Site</b><br/><code>report/</code>"]
    PL --> EVAL["<b>Evaluation</b><br/><code>evaluate</code> · <code>forward</code>"]
    PL --> LLM["<b>LLM</b> · <code>grading.py</code><br/>Gemini client imported<br/>only inside the call"]
    SITE --> EVAL
    SITE -->|"gate rules only"| LLM
    EVAL -->|"gate rules only"| LLM
    NET --> CORE
    SITE --> CORE
    EVAL --> CORE
    subgraph CORE["Scoring core"]
        direction LR
        ME["<code>metrics/</code>"] --> RA["<code>filters.py</code> · <code>ranking.py</code>"]
    end
    CORE -->|"its only imports"| FND["<b>Foundations</b><br/><code>settings</code> · <code>universe</code> · <code>fx</code> · <code>inflation</code>"]

    classDef pure fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4d
    classDef ext fill:#fef3c7,stroke:#b45309,color:#4a2a04
    class ME,RA,FND pure
    class NET,LLM ext
    style CORE stroke:#1d4ed8,stroke-width:3px
```

`tests/test_layers.py` parses every import, lazy ones included, and fails if any of these rules breaks:

- The scoring core (`metrics/`, `ranking.py`, `filters.py`, `settings.py`) never imports the site, the downloads,
  the LLM, the pipeline or the evaluation.
- The site never imports the command line, the pipeline, the downloads or `evaluate.py`.
- Only the entry points (`cli.py`, `pipeline.py`) import the pipeline or the command line.
- `grading.py` reads nothing from the site: it builds its input from the ranked data.

The site and the evaluation read the grade's gate rules (constants and pure functions) from `grading.py`. The
Gemini SDK is imported only inside the one function that calls it.

[Back to contents](#contents)

## The LLM boundary

**The model judges; it does not score.**

| Aspect | Design |
|---|---|
| Input | The company's description and statements, never its price, yields or the system's conclusions (scores, ranks, badges), so the grade judges the business, not the stock |
| Process | Two independent grading passes (`gemini-4-argon`) averaged, then a synthesis by a cheaper model (`gemini-4-hydrogen`) |
| Output | Moat and Management, 1 to 5. A company below the bar stays on its list, shaded in a fold under it. Scores and ranks are untouched |
| Checks of the numbers | One pass per listed company that clears the grade: are the earnings a normal year (cycle, one-offs, AI risk, idle cash), or does the book hold (with a fire-sale, going-concern and buyer's estimate of the net assets)? A fail shades the row like a grade fail; the net-asset estimate gates and orders the two discount-to-NAV lists |
| Value per share | None since Dec 13, 2026: the pipeline serves facts, grades and checks, and the `outperform-15y` skill does the valuing. The two AI value passes and the Margin of safety list they ordered (Nov 29 to Dec 13, 2026) were removed |
| Caching | One row per company (and check kind), keyed on a hash of prompt, models, passes and input format. Redone only when that hash, the latest annual report or the one-year age limit says so |
| Cost control | At most 60 grades per run, a `--dry-run` estimate before spending, tokens and `Cost_USD` stored per company; rewording the synthesis never re-runs the costly passes |


[Back to contents](#contents)

## Agent skills (decision layer)

**The pipeline organizes facts and comparable scores; three local agent skills in `.claude/skills/` turn those facts into screening, 15-year appraisals and 6-year portfolio trades.**

```mermaid
flowchart TB
    subgraph PIPE["fq pipeline (descriptive & comparable)"]
        direction LR
        RK[("<code>ranked_*.parquet</code><br/>metrics, scores, metadata")]
        GD[("<code>grades</code> · <code>checks</code>")]
        SITE["<code>report/agent_picks.py</code><br/>static site tab"]
    end

    Y(["Yahoo Finance<br/>live quotes &amp; share counts"])

    subgraph SKILLS["Decision layer (.claude/skills/)"]
        direction TB
        SC["<b>1. screen-outperform</b><br/>price-aware prior<br/><code>screen.py</code>"]
        O15["<b>2. outperform-15y</b><br/>price-blind 15y appraisal<br/><code>dossier.py</code> · <code>returns.py</code> · <code>reveal.py</code>"]
        P6["<b>3. portfolio-6y</b><br/>6y after-tax portfolio trades<br/><code>advise.py</code> · <code>horizon.py</code> · <code>compare.py</code>"]
        AN[("<code>output/analyses/</code><br/>locked appraisals, reveals,<br/><code>history.json</code>, <code>ledger.jsonl</code>")]
        PF[("<code>output/analyses/portfolio/</code><br/>private holdings, tax, advice,<br/><code>ledger.jsonl</code>")]
    end

    RK --> SC
    GD --> SC
    RK --> O15
    GD --> O15
    RK -->|"tickers, sector,<br/>country, FX"| P6
    SC -->|"shuffled tickers only<br/>(+24h explained.json firewall)"| O15
    O15 -->|"write once, lock"| AN
    AN -.->|"exclude done &amp; --calibrate"| SC
    AN -->|"locked appraisals,<br/>returns.py, sp500.json"| P6
    P6 --> PF
    O15 -.->|"fq research (budget-capped)"| GD
    AN -.->|"history.json"| SITE
    Y -->|"price-free facts (dossier)<br/>&amp; live USD price (reveal)"| O15
    Y -->|"live USD prices"| P6

    classDef store fill:#e5e7eb,stroke:#374151,color:#111827
    classDef ext fill:#fef3c7,stroke:#b45309,color:#4a2a04
    classDef pure fill:#dbeafe,stroke:#1d4ed8,color:#0b1f4d
    class RK,GD,AN,PF store
    class Y ext
    class SC,O15,P6,SITE pure
```

### Roles and invariants

- **Price-blind firewall (`screen-outperform` → `outperform-15y`).** `screen.py` uses price-aware yields and multiples to surface the best candidates, but its default output is a shuffled list of ticker symbols with zero figures. Running `screen.py --explain` writes those tickers to `output/analyses/.work/explained.json`, and `dossier.py` refuses to appraise them for 24 hours. Inside `outperform-15y`, an anonymous-numbers pass sets baseline cases before the named dossier is read, and `reveal.py` applies winner's-curse shrinkage to the resulting probabilities.
- **15-year business appraisal → 6-year after-tax portfolio (`outperform-15y` → `portfolio-6y`).** `outperform-15y` is single-stock, tax-agnostic and filters for 15-year business durability against the S&P 500 + 4 pts/yr. `portfolio-6y` intentionally does not run a separate 6-year valuation: it imports `outperform-15y`'s `returns.py` engine and `sp500.json`, slices the locked bear/base/bull cash-flow paths at year 6, layers on the owner's private tax rates and broker fees (`settings.local.json`), and simulates all holdings together on shared world/sector/country/FX/ruin factors using metadata read from `data/ranked_*.parquet`.
- **Single writer per record.** Only `outperform-15y` writes appraisals, reveals and `output/analyses/ledger.jsonl`. `portfolio-6y` reads them as locked and never pays for a new appraisal (an unappraised holding stops the run).
- **Controlled back-channels only.** No skill ever modifies Value, Quality or `Rank`. Two bounded links connect `outperform-15y` back to the pipeline:
  1. `research.py` may invoke `fq research` (under a hard EUR/USD budget cap) to fill missing grades or checks for qualifying `WATCH` / `OUTPERFORM CANDIDATE` names, upserting into `data/grades.parquet` and `data/checks.parquet`.
  2. `src/fq/report/agent_picks.py` reads `output/analyses/history.json` when building the static site to populate the *Agent's 15-year picks* list.
- **Private data stays local.** Holdings, gain percentages, tax rates (`settings.local.json`) and portfolio advice live in gitignored directories and never enter tracked files or the published site.

[Back to contents](#contents)

## Quality attributes

| Attribute | How it is achieved | Where |
|---|---|---|
| Reproducibility | Deterministic core; each snapshot carries a hash of the scoring code; dated raw archives let any past date be rescored with today's method | `evaluate.method_fingerprint`, `pipeline.rescore` |
| Reliability | Atomic parquet writes; schema check on load; the forward test and grading are isolated, so their failure never blocks the site | `fetch.save_raw`, `health.check_schema`, `pipeline.forward_step` |
| Data quality | Unit-error and anomaly checks, the TTM and exchange-rate source and anomaly notes per company, suspect companies kept off every list | `metrics/cleaning.py`, `ranking.trusted` |
| Cost | Incremental fetching; grades cached on a hash with a per-run cap | `refresh.select`, `grading.due` |
| Performance | Unchanged company pages skipped by fingerprint; capped render processes for an 8 GB machine; the full ranking's rows load lazily | `company_page.PAGE_INPUTS`, `FQ_RENDER_WORKERS` |
| Security and privacy | Autoescape on untrusted text, secrets from the environment, private stores gitignored, site behind access control | `report/html.py`, `.gitignore` |
| Maintainability | Import layers tested; one registry of lists; ticker lists and overrides as text; a generated column catalogue | `tests/test_layers.py`, `report/highlights.TABS`, `fq.columns` |

[Back to contents](#contents)

## Trade-offs

| Choice | Instead of | Why | Revisit when |
|---|---|---|---|
| Parquet files | A database | One writer, batch access, wide columnar tables, no server to run | Several writers or concurrent readers |
| Static site | A web app | No server to secure, free hosting, cacheable pages | Readers need their own queries |
| Batch runs | Streaming | Fundamentals change quarterly, and the scores look years ahead, so weekly prices are enough | If the method comes to need daily prices |
| LLM at the edge | LLM inside the scores | Scores must be reproducible, cheap and explainable line by line | Not for scores |
| One machine | Cloud jobs | The stores take under 1 GB, most of it dated archives; the 8 GB memory limit is handled by capping render workers | The universe grows tenfold |
| Criteria chosen by reasoning | Weights fitted to past returns | Weights fitted to price history tend to overfit; the forward test measures the result instead | — |

[Back to contents](#contents)

## Failure modes

| What fails | How it is detected | What happens |
|---|---|---|
| Yahoo renames or drops a row | Coverage warning in `health.py` | Aliases and composites rebuild it; a new alias fixes the rest |
| Rate limiting | Fetch errors | Threads take turns; the budget defers the rest to the next run |
| Cache from an older schema | `SCHEMA_VERSION` check | `fetch` discards it; `rank` refuses it |
| Run killed mid-write | — | Temp file plus rename: the previous file stays whole |
| Gemini error or no API key | Exception or missing key | Grading skipped and logged; the site builds with the grades it has |
| Forward test error | Exception | Logged; the report is still built |
| Month-end download gap | More than 20% of tickers unpriced | The month is not stored, and is retried next run |
| A company is delisted | No price after a mark | Held at its last value and marked `Stale` |

[Back to contents](#contents)

## Operations and testing

- **Environment:** `uv` with a locked `uv.lock` (yfinance pinned); lint and format with Ruff.
- **Tests:** about 800+ offline tests (588 pipeline tests in `tests/`, 219 skill tests in `.claude/skills/`), with no network. They cover method rules, extraction edge cases taken
  from real failures, the layer and skill-boundary rules, agreement between the front page and company pages, and forward-test
  accounting.
- **Schedule:** a monthly job refreshes prices and adds the month-end to the forward test. Deploying is always by
  hand.

[Back to contents](#contents)

## How the project is developed

**Developed with an AI coding agent under written rules:**

- A short instructions file (`CLAUDE.md`, kept out of this repository) is loaded by the agent every session: layout, rules (for example "LLM only in `grading.py`", "never delete `data/forward/`") and recipes for
  adding a list, a criterion or a metric step.
- Private decision records give each choice its date and reason, so a later change can be judged against why
  the current one was made.
- The main rules are enforced by tests: import layers, the LLM boundary, front-page and
  company-page agreement.
- A backlog lists known work that is parked until it is chosen.

[Back to contents](#contents)
