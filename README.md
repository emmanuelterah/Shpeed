# Shpeed

**An open-source Formula 1 race simulator that forecasts every race as a set of honest probabilities, and publishes its track record so anyone can check how good those probabilities are.**

Before each Grand Prix, Shpeed simulates the race lap by lap, thousands of times. Each run samples car pace, tyre wear, pit strategy, overtakes, safety cars and retirements. From the outcomes it computes the probability of every driver finishing in every position. After the race, it scores that forecast against the official result in public.

> **Project status: Phase 8 of 10 (delivery).** Everything from the data pipeline to forecast publishing is built and passes the full test suite locally: three baselines, the Bayesian pace model, tyre and strategy models, the lap-by-lap Monte Carlo simulator with race events, the regulation-reset study, the publishing pipeline and the web app. On the 2021–2022 backtest the simulator scores RPS 0.1249 against 0.1368 for the Plackett–Luce baseline. No live race weekend has run yet (GitHub Actions has not run a job on the repository and `predictions/` is empty), so there are no real forecasts yet; the target is the 2027 season opener. See [What works today](#what-works-today) and [ROADMAP.md](ROADMAP.md).
>
> Shpeed is an unofficial project. It is not associated with Formula 1, the FIA or any team.

---

## Contents

- [What Shpeed does](#what-shpeed-does)
- [Why it exists](#why-it-exists)
- [How it works](#how-it-works)
- [What works today](#what-works-today)
- [Getting started](#getting-started)
- [Using the API](#using-the-api)
- [The web app](#the-web-app)
- [Project structure](#project-structure)
- [Engineering principles](#engineering-principles)
- [Data sources and licensing](#data-sources-and-licensing)
- [Roadmap](#roadmap)
- [Contributing](#contributing)
- [FAQ](#faq)
- [Licence and acknowledgements](#licence-and-acknowledgements)

---

## What Shpeed does

For each race, after qualifying, Shpeed answers questions like these:

| Question | Example answer (illustrative) |
|---|---|
| Who is likely to win? | Driver A 31%, Driver B 24%, Driver C 19% … |
| What are the chances of a podium, or of scoring points? | Driver D: podium 49%, points 92% |
| How likely is a driver to retire? | Driver F: 10% chance of not finishing |
| How much does the forecast depend on rain? | Rain probability at forecast time: 15% |

Every forecast is a **probability matrix**: one row per driver, one column per finishing position, plus a "did not finish" probability. Win, podium and points chances are all read off that matrix.

Each published forecast also records **exactly how it was made**: the code version, model version, data snapshot, random seed and the moment its data was frozen. Anyone can re-run it and get the same numbers. Once the race starts, a forecast is never changed.

## Why it exists

Most F1 predictions are opinions, or models that are never scored. Shpeed aims to be:

- **Probabilistic.** It gives a chance for every outcome, not just a predicted winner, because races are uncertain and the uncertainty is the useful part.
- **Accountable.** It scores every forecast after the race with proper scoring rules (Brier score, log loss, ranked probability score) and publishes a calibration chart. When it says 30%, that should happen about 30% of the time.
- **Reproducible.** It uses public data only, open code, and records exactly which data and code produced each forecast.
- **A research tool.** Its headline question comes from the 2026 regulation reset: *when history stops being a reliable guide, how quickly can a model become accurate again, and which approach gets there fastest?* The project studies the 2022 and 2026 resets to find out.

## How it works

```mermaid
flowchart LR
  A[Public data<br/>FastF1 · Jolpica-F1] --> B[Fetch, clean<br/>and validate]
  B --> C[(Local data store<br/>versioned snapshots)]
  C -->|data up to the end<br/>of qualifying only| D[Models<br/>pace · tyres · strategy<br/>overtaking · race events]
  D --> E[Monte Carlo engine<br/>10,000 races, lap by lap]
  E --> F[Probability matrix]
  F --> G[Published forecast<br/>+ provenance]
  F --> H[Backtest scoring<br/>on past seasons]
  G --> I[Web app · API]
```

1. **Collect.** Lap times, tyre stints, weather, track status and race-control messages come from [FastF1](https://docs.fastf1.dev/) (2018 onwards). Results, grids and pit stops back to 1950 come from [Jolpica-F1](https://github.com/jolpica/jolpica-f1), the successor to the Ergast API.
2. **Store safely.** Data is validated, then committed to a local DuckLake store (Parquet files with a transactional catalog). Every sync is all-or-nothing and creates a numbered snapshot, so a forecast can always point to the exact data it used.
3. **Model.** Bayesian models estimate:
   - each car's and driver's race pace, updated after every practice session;
   - how each tyre compound wears at each circuit;
   - which pit strategies teams are likely to choose;
   - how hard it is to overtake;
   - how often safety cars, retirements and first-lap incidents happen.
4. **Simulate.** The engine runs the race 10,000 times. Each lap it samples lap times, rolls for events, resolves overtakes and executes pit stops. All runs are vectorised in NumPy and seeded, so results are reproducible.
5. **Publish and score.** After qualifying, the forecast is published as JSON with its provenance. After the race, it is scored against the official result, and the season scoreboard and calibration chart update.
6. **Prove it on history first.** A walk-forward backtester replays past seasons race by race (2021–2022 are recorded so far; 2022–2025 once their laps are synced). It uses the same code as the live forecast and cannot see data from after each race's cutoff. A model is only merged if it beats simple baselines; the strongest baseline is a Plackett–Luce ranking model.

The full design (components, boundaries, data flow and decisions) is in [ARCHITECTURE.md](ARCHITECTURE.md), with hand-drawn diagrams in `docs/architecture/Shpeed Architecture.html`.

## What works today

| Area | Status |
|---|---|
| Repository structure, CI, linting, strict typing, import-layer checks | ✅ In place |
| Core domain types, interfaces (ports), probability matrix, scoring metrics | ✅ Built, with unit and property tests |
| Read-only API (`/health`, `/predictions`, `/predictions/index`, `/predictions/latest`, `/predictions/{season}/{round}`) | ✅ Built, tested against the shared schemas |
| Web app: Race, Season scoreboard, Calibration and About screens, Apple-style design system, WCAG AA in both themes | ✅ Built; shows clearly labelled sample data in development |
| Docker Compose stack (API + web), with a hot-reload development mode | ✅ In place |
| Data ingestion: `f1sim data sync`, `verify`, `report`, `gc` | ✅ Built and tested; 2021–2022 synced locally |
| Baselines (grid + noise, Elo, Plackett–Luce) and the walk-forward backtester: `f1sim backtest` with leakage guard, report, benchmark records and regression gate | ✅ Built and tested; real 2021–2022 scores recorded in `benchmarks/` |
| Pace model: fuel and track-evolution corrections, Bayesian team, engine and driver pace updated after every session (`f1sim pace fit`, `check`, `reference`, `update`), registered as the `pace` predictor | ✅ Built and tested; hyperparameters fitted on 2021 (`configs/pace_hyper.json`); RPS 0.1312 on 2021–2022 |
| Tyres and strategy: pooled degradation curves, warm-up, pit loss, team stop times and a strategy chooser (`f1sim tyres fit`, `check`, `windows`) | ✅ Built and tested; held-out stint RMSE 1.07 s on 2022 (`configs/tyre_model.json`) |
| Monte Carlo race simulator: cumulative-time race state and an ordered pipeline of lap steps, registered as the `simulator` predictor and used by `f1sim predict` | ✅ Built and tested; 10,000 runs of one race in about 5 s; RPS 0.1249 on 2021–2022, the best recorded model |
| Race events: safety car and VSC, reliability, lap 1, in-race penalties, traffic, rain; each can be switched off (`f1sim backtest --ablate`, `f1sim report ablation`) | ✅ Built; [`docs/ablation.md`](docs/ablation.md) flags the safety car at the edge of the noise band, and the keep-or-drop decision is still open |
| Regulation-reset study: four prior-handling strategies compared across a reset (`f1sim report recovery`) | 🚧 2022 reset run ([`docs/research/`](docs/research/), [notebook](notebooks/)); 2014 and 2026 declared but not yet synced |
| Forecast publishing and scoring: `f1sim predict`, `f1sim report score`, lights-out lock (ADR-0011), scheduled race-weekend workflow with retry and alerting | 🔍 Built and tested locally; waiting for its first live race weekend (GitHub Actions runs are currently refused) |
| Public v1.0 with live forecasts | 🔜 Phase 9, targeted for the 2027 season opener |

### Publishing a forecast

```bash
uv run f1sim predict --season 2027 --latest            # newest weekend past qualifying
uv run f1sim report score --season 2027 --latest       # score the newest finished race
uv run f1sim predict --season 2027 --round 3 --no-commit
```

Each command writes `predictions/<season>/<round>.json` and the rebuilt
`predictions/index.json`, and commits both in one commit. Before lights out, a re-run with
new data (a grid penalty, say) replaces the forecast and a re-run with the same result does
nothing; after lights out only the score can be added. The race-weekend workflow runs exactly
this through `scripts/race_weekend.sh`.

## Getting started

### Option 1: Docker (recommended)

You need [Docker Desktop](https://www.docker.com/products/docker-desktop/), or Docker Engine with Compose v2.24 or later.

```bash
git clone <your-fork-url> shpeed && cd shpeed
docker compose up --build
```

| Open | What you get |
|---|---|
| http://localhost:8080 | The web app (nginx serving the built frontend; `/api` is proxied to the API) |
| http://localhost:8000/docs | Interactive API documentation |

For development, with code changes applied live on both sides:

```bash
docker compose -f compose.yaml -f compose.dev.yaml up --build
```

The web app stays on http://localhost:8080 (now the Vite dev server with hot reload), and the API restarts when files in `src/` change. Stop with `Ctrl+C`; remove the containers with `docker compose down`.

Both ports are published on `127.0.0.1` only, so the stack is not reachable from the rest of your network. Three variables adjust it:

| Variable | Default | Purpose |
|---|---|---|
| `SHPEED_WEB_PORT` | `8080` | Host port for the web app |
| `SHPEED_API_PORT` | `8000` | Host port for the API |
| `SHPEED_PREDICTIONS` | `./predictions` | Folder mounted read-only as the published forecasts |

For example, if a port is taken (common on Windows), `SHPEED_WEB_PORT=8081 SHPEED_API_PORT=8001 docker compose up --build`. To click through the app with the sample forecasts the end-to-end tests use, run `SHPEED_PREDICTIONS=./frontend/e2e/fixtures/predictions docker compose up`.

### Option 2: Run locally

You need Python 3.12 with [uv](https://docs.astral.sh/uv/getting-started/installation/), and Node 20+ with [pnpm](https://pnpm.io/installation).

**Backend**

```bash
uv sync --all-extras                                  # environment from the lockfile
uv run pytest                                         # tests
uv run uvicorn f1sim.api.app:app --reload             # API on http://localhost:8000
uv run f1sim --help                                   # command-line interface
```

**Load real data** (needs internet access; the first season takes a while because FastF1 downloads every session, later runs only fetch what is new):

```bash
uv run f1sim data sync --season 2022                  # Jolpica results + FastF1 laps, weather, track status
uv run f1sim data verify                              # every stored file present
uv run f1sim data report --season 2022                # per-session data-quality table
```

> F1's live-timing archive now requires an F1TV account, so FastF1 can only download
> 2021 and 2022 from its public mirror without one; those are the seasons the recorded
> benchmarks use. With an F1TV login (`python -m fastf1 auth f1tv`) later seasons sync too.

**Backtest the baselines** (after syncing the seasons you want to score, plus one earlier season for the models to learn from):

```bash
uv run f1sim backtest --model all --seasons 2021-2022 --report backtest.md   # leaderboard, calibration, per race
uv run f1sim backtest --model elo --seasons 2021-2022 --record                # append to benchmarks/elo.json
uv run f1sim backtest --model elo --seasons 2021-2022 --check                 # exit 1 if RPS got worse
```

Each race is forecast using only data available when qualifying ended ([ADR-0005](docs/adr/0005-backtest-cutoff-and-grid.md)); a model that reads further fails the run.

**Fit and check the pace model**:

```bash
uv run f1sim pace fit --seasons 2021-2023                     # NUTS; writes configs/pace_hyper.json
uv run f1sim pace fit --seasons 2021-2023 --method laplace    # much faster approximation
uv run f1sim pace check --seasons 2021-2024 --holdout 2024    # calibration on held-out races
uv run f1sim pace reference --seasons 2024                    # mixed-effects sanity check
uv run f1sim pace update --season 2025 --round 5              # weekend update from the saved state
uv run f1sim backtest --model pace,plackett_luce --seasons 2024
```

The model and its design choices are described in [ADR-0006](docs/adr/0006-pace-model.md).

**Fit the tyre and strategy models, then run the simulator** ([ADR-0007](docs/adr/0007-tyres-and-strategy.md), [ADR-0008](docs/adr/0008-race-simulator.md)):

```bash
uv run f1sim tyres fit                                        # writes configs/tyre_model.json
uv run f1sim tyres check --seasons 2021 --holdout 2022        # held-out stint RMSE, the Phase 4 gate
uv run f1sim tyres windows --train 2021 --holdout 2022        # share of real stops inside pit windows
uv run f1sim backtest --model simulator --seasons 2021-2022
uv run f1sim backtest --model simulator --seasons 2021-2022 --ablate safety_car,rain
```

**Research reports** ([ADR-0009](docs/adr/0009-race-events.md), [ADR-0010](docs/adr/0010-regulation-reset-study.md)):

```bash
uv run f1sim report ablation --seasons 2021-2022              # writes docs/ablation.md
uv run f1sim report recovery --experiment reg-2022            # writes docs/research/regulation-reset.md
```

Event components for `--ablate` are `lap1`, `safety_car`, `reliability`, `rain`, `traffic` and `penalties`. Recovery strategies are `full`, `decay`, `reset` and `testing`; experiments are declared in `configs/natural-experiments.yaml`.

**Frontend** (in a second terminal)

```bash
cd frontend
pnpm install
pnpm dev                                              # http://localhost:5173 with sample data
VITE_API_URL=/api pnpm dev                            # or: read from the local API on :8000
```

On Windows PowerShell, set the variable first: `$env:VITE_API_URL="/api"; pnpm dev`.

**Quality checks** (the same ones CI runs)

```bash
uv run ruff check . && uv run ruff format --check . && uv run pyright && uv run lint-imports && uv run pytest
cd frontend && pnpm lint && pnpm typecheck && pnpm test && pnpm build
```

### Configuration

Settings are read from environment variables prefixed `F1SIM_`, or from a `.env` file in the repository root (git ignores it). `src/f1sim/settings.py` is the only place they are read.

| Variable | Default | Purpose |
|---|---|---|
| `F1SIM_DATA_DIR` | `data` | Local data store location (`<data_dir>/lake` is DuckLake, `<data_dir>/state` holds fitted model states) |
| `F1SIM_CACHE_DIR` | `data/cache` | HTTP and FastF1 caches |
| `F1SIM_PREDICTIONS_DIR` | `predictions` | Where published forecasts are read from and written to |
| `F1SIM_LOG_LEVEL` | `INFO` | Log level (JSON logs, each run tagged with a `run_id`) |
| `F1SIM_SEED` | `20261012` | Default random seed |
| `F1SIM_N_SIMS` | `10000` | Simulations per race |
| `F1SIM_SIM_TIME_BUDGET_S` | `60.0` | Time budget for one race simulation, in seconds |
| `F1SIM_CORS_ORIGINS` | `[]` | Browser origins allowed to call the API directly, as a JSON list |
| `F1SIM_PACE_HYPER_PATH` | `configs/pace_hyper.json` | Fitted pace hyperparameters (built-in defaults while missing) |
| `F1SIM_TYRE_MODEL_PATH` | `configs/tyre_model.json` | Fitted tyre and strategy model |
| `F1SIM_RULES_DIR` | `configs/rules` | Folder of `<season>.yaml` season-rules files |
| `F1SIM_EXPERIMENTS_PATH` | `configs/natural-experiments.yaml` | Natural-experiment manifest for the regulation-reset study |

## Using the API

The API is **read-only**. It serves the published forecasts in `predictions/` and never writes anything.

| Endpoint | Returns |
|---|---|
| `GET /health` | Service status and version |
| `GET /predictions` | Every published race, oldest first: `[{"season": 2027, "round": 1}, …]` |
| `GET /predictions/index` | The scoreboard and calibration (`predictions/index.json`, [schema](schemas/predictions-index.v1.schema.json)), or `404` |
| `GET /predictions/latest` | The most recent forecast, or `404` if none is published yet |
| `GET /predictions/{season}/{round}` | One race's forecast, or `404` |

A forecast looks like this (abridged; the full contract is [`schemas/prediction-record.v1.schema.json`](schemas/prediction-record.v1.schema.json)):

```json
{
  "schema_version": 1,
  "season": 2027,
  "round": 1,
  "data_cutoff": "2027-03-13T16:02:11Z",
  "snapshot_id": 42,
  "model_version": "0.9.0",
  "git_commit": "a1b2c3d",
  "n_sims": 10000,
  "seed": 20270313,
  "p_rain": 0.15,
  "drivers": [
    { "driver_id": "...", "p_position": [0.31, 0.22, 0.14, "..."], "p_dnf": 0.06 }
  ],
  "score": null
}
```

`p_position[k]` is the probability of finishing in position k+1. Together with `p_dnf`, each driver's probabilities sum to 1. `score` is filled in by the post-race scoring run with the Brier scores, log loss, ranked probability score and each driver's official finishing position.

## The web app

The frontend in [`frontend/`](frontend/) is a React + TypeScript app built with Vite. It follows Apple's Human Interface Guidelines: a clear type hierarchy, semantic light and dark colours, translucent navigation bars, inset grouped lists and a segmented control for Win / Podium / Points. Phones get a tab bar; iPad and Mac widths get a sidebar. The design rules are in [`frontend/DESIGN.md`](frontend/DESIGN.md).

| Screen | Shows |
|---|---|
| Race | The latest forecast (or any race from the Season screen), with win, podium and points probabilities per driver and the provenance needed to reproduce it |
| Season | Every published race, its score, and the season's average scores |
| Calibration | Predicted versus observed frequencies, as a chart and a table |
| About | How the forecasts are made |

The same build works in two modes. With `VITE_API_URL` set (as in Docker), it reads from the API. Without it (as on GitHub Pages), it reads the static `predictions/` files.

## Project structure

```
shpeed/
├── src/f1sim/                  Python package
│   ├── core/                   domain logic with no I/O libraries (enforced in CI)
│   │   ├── domain/             race state, probability matrix, identifiers
│   │   ├── ports/              interfaces: SourceAdapter, DataReader/Writer, Predictor, LapStep, Publisher
│   │   ├── engine/             Monte Carlo race loop
│   │   ├── scoring/            Brier, ranked probability score, calibration
│   │   └── usecases/           sync, planning, backtest, predict, simulate, score, publish, scoreboard
│   ├── adapters/               FastF1, Jolpica, DuckLake store, models, race-mechanic steps, publishers
│   ├── api/                    read-only FastAPI service
│   ├── reports/                backtest, data-quality, pit-window, ablation and recovery reports
│   ├── resources/              data shipped in the wheel: circuits, engine suppliers, team lineage
│   ├── settings.py             typed settings (the only place env vars are read)
│   ├── live.py                 wiring for predict and report score
│   └── cli.py                  command line; wires adapters into the core
├── frontend/                   React + TypeScript web app and design system
├── schemas/                    JSON Schema shared by backend and frontend
├── configs/                    season rules, fitted model files, natural experiments, ID mapping notes
├── typings/                    type stubs for untyped libraries (used by pyright and Pylance)
├── tests/                      unit · property · contract · integration · performance
├── predictions/                published forecasts, one JSON file per race
├── benchmarks/                 recorded backtest scores per model
├── docker/  compose.yaml       container images and the local stack
├── docs/                       decision records, architecture, planning, guides, research, ablation
├── notebooks/                  research notebooks (regulation-reset study)
├── scripts/                    developer helpers and the race-weekend runner
└── data/                       local data store (git-ignored, rebuilt by sync)
```

## Engineering principles

Shpeed is built to be maintained for years by more than one person. The details are in [ARCHITECTURE.md](ARCHITECTURE.md) and [CONTRIBUTING.md](CONTRIBUTING.md); in short:

- **SOLID, through ports and adapters.** The core owns small interfaces and never imports heavy libraries. FastF1, DuckDB, PyMC and FastAPI live in adapters behind those interfaces. Swapping one library touches one adapter, and import-linter fails CI if the rule is broken.
- **ACID where state is stored.** Each data sync is one transaction: all of it is committed, or none of it. Validation runs before commit. Forecasts read a pinned snapshot, so a sync in progress can never leak into a forecast. Published forecasts are written atomically and never edited after the race starts.
- **No look-ahead.** Models can only read data from before the cutoff. A test plants future data and fails loudly if any of it is read.
- **Earned complexity.** A model component is merged only if it improves the backtest, and kept only if switching it off makes the backtest worse.
- **Quality gates on every change:**
  - linting (Ruff, ESLint, Prettier) and strict type-checking (Pyright, TypeScript);
  - 85% test coverage on core code;
  - property-based tests for race-state and probability invariants;
  - offline tests that replay recorded data;
  - a dependency vulnerability audit;
  - a Docker build and smoke test.
- **Decisions are written down.** Anything hard to reverse gets an architecture decision record in [`docs/adr/`](docs/adr/).

## Data sources and licensing

- **FastF1** provides lap timing, telemetry and session data from 2018. **Jolpica-F1** provides historical results.
- **Raw data is never committed or redistributed** ([ADR-0001](docs/adr/0001-raw-data-never-committed.md)). It is fetched by code into `data/`, which git ignores. The project publishes only derived forecasts and scores.
- **No F1 or team marks.** The web app uses no Formula 1 or team logos or trademarks. Teams are shown by name with neutral colours.

## Roadmap

Ten phases over about 26 weeks take the project from an empty repository to v1.0:

| Phase | Focus |
|---|---|
| 0 | Foundations: repo, tooling, CI, scaffold |
| 1 | Data ingestion and the transactional store |
| 2 | Baselines and the evaluation harness |
| 3 | Pace model |
| 4 | Tyres and strategy |
| 5 | Monte Carlo race simulator (**v0.1 MVP**) |
| 6 | Race events: safety cars, retirements, lap 1, weather |
| 7 | Regulation-reset study |
| 8 | Automated delivery and the web app |
| 9 | Open-source launch (**v1.0**) |

Each phase ends with a gate it must pass before the next begins. All 130 features, with their acceptance criteria, dependencies and status, are in [ROADMAP.md](ROADMAP.md).

## Contributing

Contributions are welcome once the project reaches its public launch, and feedback is welcome now.

1. Pick a feature from [ROADMAP.md](ROADMAP.md) whose dependencies are done.
2. Branch as `feat/<ID>-short-name` (for example `feat/P1-02-fastf1-adapter`).
3. Open a pull request titled with [Conventional Commits](https://www.conventionalcommits.org/) and the feature ID.
4. Meet the definition of done: tests, green CI, the feature's acceptance criterion demonstrated, docs or ADR updated, and a changelog entry.

[CONTRIBUTING.md](CONTRIBUTING.md) has the full workflow. To add a model, a race mechanic or a data source, see [docs/guides/adding-a-component.md](docs/guides/adding-a-component.md).

## FAQ

**Is this a betting tool?**
No. Shpeed is a research and forecasting project. Its probabilities are estimates with real uncertainty, published to be scored, not advice.

**Why not just predict the winner?**
A single pick hides how confident the model is. A probability for every outcome can be checked: across many races, events forecast at 30% should happen about 30% of the time.

**Why does the forecast freeze after qualifying?**
So every forecast is made on the same footing, and so the backtest on past seasons measures exactly what the live system does.

**How accurate is it?**
On the 2021–2022 backtest (44 races) the simulator scores a ranked probability score of 0.1249, against 0.1368 for the Plackett–Luce baseline; part of that period was used for fitting, so 2022 (0.1292) is the fairer out-of-sample figure. The latest scores are in [`benchmarks/`](benchmarks/README.md). Backtest results for 2022–2025, and the live track record from 2027, will be published with every model release.

**Can I run it without Docker?**
Yes. See [Option 2: Run locally](#option-2-run-locally).

## Licence and acknowledgements

Shpeed is released under the [Apache License, Version 2.0](LICENSE).

It builds on the work of the [FastF1](https://github.com/theOehrly/Fast-F1) and [Jolpica-F1](https://github.com/jolpica/jolpica-f1) projects, without which public F1 data analysis would not be possible.
