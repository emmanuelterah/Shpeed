# Shpeed Architecture

Draft 4 · 30 Nov 2026 · companion to `docs/architecture/Shpeed Architecture.html` (the full diagrams) and `ROADMAP.md` (what gets built when).

Shpeed (`f1sim`) is an open-source F1 race simulator. It fetches public timing data, fits Bayesian models of pace, tyres, strategy and race events, simulates each race lap by lap thousands of times, and publishes a probability for every driver finishing in every position.

The diagrams below are Mermaid, so they render on GitHub and in most Markdown editors.

---

## 1. System overview

```mermaid
flowchart LR
  subgraph SRC[Sources]
    FF1[FastF1<br/>laps · telemetry · weather<br/>2018→]
    JOL[Jolpica-F1<br/>results · grids · pit stops<br/>1950→]
    OF1[OpenF1<br/>to evaluate]:::opt
    WX[Rain forecast<br/>at cutoff]
  end

  subgraph LOCAL[LOCAL ONLY · raw data never committed or published]
    direction TB
    FETCH[Fetch & sync<br/>cache · backoff · incremental]
    CANON[Canonicalise<br/>keys · team lineage]
    VAL[Validate<br/>pandera · clean_lap]
    LAKE[(DuckLake store<br/>Parquet + snapshot catalog)]
    CACHE[(Fitted-state cache)]
    CFG[configs/<br/>rules/season.yaml]
    FETCH --> CANON --> VAL -->|commit txn| LAKE
  end

  CUT{{DATA CUTOFF<br/>after qualifying}}:::gate

  subgraph MODELS[f1sim models]
    PACE[Pace model · P3]
    TYRE[Tyres & pit loss · P4]
    STRAT[Strategy · P4]
    OVT[Overtaking · P5]
    HAZ[Event hazards · P6]
  end

  ENGINE[Monte Carlo race engine · P5<br/>N runs × 22 cars, lap by lap]
  MATRIX[Probability matrix<br/>22 × 22 + P DNF]

  subgraph EVAL[f1sim eval]
    BT[Walk-forward backtester]
    BASE[Baselines<br/>grid · Elo · Plackett–Luce]
    SCORE[Scoring<br/>Brier · log loss · RPS]
  end

  PUB{{PUBLISH BOUNDARY<br/>derived predictions only}}:::gate
  REC[Prediction record JSON<br/>+ provenance]
  SITE[GitHub Pages site]
  API[FastAPI read-only]

  FF1 & JOL & WX --> FETCH
  OF1 -.-> FETCH
  LAKE -->|read @snapshot| CUT
  CACHE <-->|load / save| CUT
  CFG -->|rules| CUT
  CUT --> PACE & TYRE & STRAT & OVT & HAZ
  PACE & TYRE & STRAT & OVT & HAZ -->|posterior draws| ENGINE
  ENGINE --> MATRIX
  MATRIX -->|backtest run| SCORE
  BASE --> SCORE
  BT -->|replay round r with its cutoff| CUT
  MATRIX -->|live run| PUB --> REC --> SITE & API

  classDef gate fill:#F8E5E1,stroke:#C2341F,color:#7a1d10
  classDef opt stroke-dasharray:4 3
```

**Two hard boundaries:**

- **Data cutoff.** Models only read data from before qualifying ends. A live prediction and a backtest replay run the same code; the backtester just moves the cutoff back in time, and a leakage guard (`CutoffReader`) fails on any read past it. The exact cutoff and grid rules are in ADR-0005.
- **Publish boundary.** Raw timing data stays on the machine (ADR-0001). Only derived predictions are published.

### Repository layout

```
Shpeed/
  src/f1sim/
    core/              # no I/O libraries (enforced by import-linter)
      domain/          # SessionKey, EventKey, RaceState, PositionMatrix
      domain/record.py # PredictionRecord: forecast + provenance + score (P8-02)
      ports/           # SourceAdapter, DataWriter, DataReader, Predictor, FittedStateStore,
                       # LapStep, Publisher, RecordReader, RecordValidator
      engine/          # Monte Carlo loop over LapSteps
      scoring/         # Brier, RPS, calibration
      usecases/        # sync, planning, backtest, predict, simulate, score, publish
                       # (lights-out lock, ADR-0011), scoreboard (index + calibration)
      errors.py
    resources/         # data shipped in the wheel: team lineage, circuits, engine suppliers
    adapters/
      sources/         # FastF1Adapter, JolpicaAdapter, shared HTTP layer
      store/           # DuckLakeStore, InMemoryStore (tests), pandera schemas, writer lock,
                       # FileStateStore (fitted model states, atomic writes)
      models/          # baselines, registry, pace (corrections, filter, NumPyro fit,
                       # checks, reference), tyres and tyre priors, strategy, pit stops,
                       # overtaking, hazards, resets (P7), simulator, ranking fit
      benchmarks.py    # benchmarks/<model>.json records and the regression gate
      steps/           # safety_car, lap_time, lap1, reliability, penalty, dirty_air,
                       # traffic, rain, pit_stop, overtake (ADR-0008, ADR-0009)
      publishers/      # git_pages (one commit per publish), local_file, index (atomic writes)
      records.py       # JSON Schema validation of published files
    api/               # read-only FastAPI service and its container health check
    reports/           # backtest, data quality, pit windows, ablation, recovery
    settings.py        # the only module that reads environment variables
    observability.py   # structlog with run_id
    cli.py             # composition root
    live.py            # wiring for predict and report score; cli_args.py parses options
  frontend/            # React + TypeScript + Vite web app (section 6)
  schemas/             # prediction-record.v1 and predictions-index.v1, shared by backend
                       # and frontend
  configs/             # rules/<season>.yaml, circuits, mapping notes
  typings/             # type stubs for untyped libraries (fastf1), used by pyright and Pylance
  tests/               # unit, property, contract, integration, perf, fixtures/recorded
  benchmarks/          # recorded backtest scores per model
  predictions/         # published prediction records and index.json
  docker/              # api.Dockerfile, web.Dockerfile, nginx.conf
  compose.yaml         # local stack; compose.dev.yaml adds hot reload
  notebooks/  scripts/  docs/{adr,architecture,planning,guides}/
  data/                # local DuckLake store, git-ignored (ADR-0001)
```

---

## 2. SOLID: ports and adapters

The core owns a few small interfaces (ports) and never imports FastF1, DuckDB, PyMC, NumPyro or FastAPI. Every heavy dependency lives in an adapter that implements a port, and `cli.py` wires them together from settings.

```mermaid
flowchart LR
  subgraph AL[Adapters]
    A1[FastF1Adapter]
    A2[JolpicaAdapter]
    A3[DuckLakeStore]
    A4[InMemoryStore · tests]
  end
  subgraph CORE[f1sim.core · owns the ports]
    P1([SourceAdapter])
    P2([DataWriter])
    P3([DataReader])
    UC[Use cases<br/>sync · backtest · simulate · score · publish]
    P4([Predictor])
    P5([LapStep])
    P6([Publisher])
    UC --> P1 & P2 & P3 & P4 & P5 & P6
  end
  subgraph AR[Adapters]
    B1[PacePredictor · SimulatorPredictor]
    B2[PlackettLuce · Elo · GridNoise]
    B3[LapTime · Overtake · PitStop · DirtyAir<br/>SafetyCar · Reliability · Lap1<br/>Penalty · Traffic · Rain]
    B4[GitPagesPublisher]
    B5[LocalFilePublisher · tests]
  end
  A1 & A2 -. implements .-> P1
  A3 & A4 -. implements .-> P2
  A3 & A4 -. implements .-> P3
  B1 & B2 -. implements .-> P4
  B3 -. implements .-> P5
  B4 & B5 -. implements .-> P6
  ROOT[Composition root · cli.py] -->|builds + injects| CORE
```

| Principle | The rule in Shpeed | How it's enforced |
|---|---|---|
| **S** · Single responsibility | Each module has one reason to change: adapters fetch, validators validate, the store commits, each LapStep models one race mechanic. | import-linter layer contracts in CI; PR checklist |
| **O** · Open/closed | New behaviour arrives as a new class or config file: a new LapStep, a registered Predictor, a new `rules/<season>.yaml`. The engine and backtester don't change. | Registries keyed by name; ablation toggles components by config |
| **L** · Liskov substitution | Any implementation of a port can replace another: every Predictor passes the same matrix invariants, every store the same read/write contract. | One contract-test suite per port, run against every implementation |
| **I** · Interface segregation | Ports are small. Reading and writing data are separate ports, so a prediction run gets a DataReader and cannot write. Predictor has only `fit` and `predict`. | Protocols kept to 1–3 methods; reviewed in ADRs |
| **D** · Dependency inversion | The core depends on ports it owns; adapters depend on the core. Only the composition root knows concrete classes. | import-linter forbids fastf1, duckdb, pymc, numpyro, fastapi imports inside `f1sim.core` |

---

## 3. ACID: where state lives

ACID applies to stored state, not to the simulation maths (pure functions plus a seed). Plain Parquet files are not transactional, so the data lake uses **DuckLake**, DuckDB's lakehouse format (v1.0, April 2026): a SQL catalog over immutable Parquet files, where every sync is one transaction and every read can be pinned to a snapshot (ADR-0002).

```mermaid
sequenceDiagram
  participant W as Sync (writer)
  participant C as DuckLake catalog
  participant R as Prediction run (reader)
  Note over C: latest snapshot = 41
  R->>C: read AT (VERSION => 41)
  W->>C: BEGIN
  W->>W: write Parquet files (not yet in catalog)
  W->>W: validate with pandera
  alt validation fails
    W->>C: ROLLBACK — nothing visible, 41 stays latest
  else validation passes
    W->>C: COMMIT (one transaction)
    Note over C: latest snapshot = 42, durable
  end
  R->>C: still reading 41, unaffected
  Note over R: next run pins 42
```

| State | Atomicity | Consistency | Isolation | Durability |
|---|---|---|---|---|
| Data lake (DuckLake) | One transaction per sync; all tables or none | pandera and schema checks before COMMIT; failure rolls back | Readers pin a snapshot; single-writer file lock | Committed catalog + immutable Parquet; `f1sim data verify` |
| Fitted-state cache | Temp file, then atomic rename | Keyed by model version, round and snapshot; schema version in header | Readers only see complete files; a key is never overwritten | fsync before rename |
| Prediction records | Record and index land in one git commit | Validated against JSON Schema v1 before writing | Workflow concurrency group, one run per round; immutable after lights out | Git history and GitHub Pages |
| Roadmap tracker | Not ACID: last write wins per feature. Fine for a single owner; `ROADMAP.md` in the repo is the versioned backup. | | | |

Every prediction record stores the snapshot ID it read, so any published forecast can be re-run against exactly the data it saw. Snapshot retention never expires a snapshot that a published prediction or benchmark cites.

---

## 4. Monte Carlo engine

`SimulatorPredictor` (`adapters/models/simulator.py`) samples each run's inputs up front (pace from the posterior, a pit strategy per driver, retirement laps, penalties, whether the race is wet), then the engine (`core/engine/engine.py`) advances N parallel runs (NumPy arrays of shape N × cars) through an ordered pipeline of `LapStep`s each lap:

1. `SafetyCarStep` — rolls safety car and VSC periods and neutralises the field
2. `LapTimeStep` — lap time from pace, tyre degradation, fuel burn and compound offset
3. `Lap1Step` — launch gains and first-lap incidents
4. `ReliabilityStep` — retirements on their sampled laps
5. `PenaltyStep` — in-race time penalties
6. `DirtyAirStep` — time lost following closely
7. `TrafficStep` — defending and traffic
8. `RainStep` — wet-weather pace, only when a run is wet
9. `PitStopStep` — stops from each driver's sampled strategy, with sampled pit loss
10. `OvertakeStep` — passes resolved in start-of-lap order from the pace gap and circuit difficulty

The event steps (safety car, lap 1, reliability, penalties, traffic, rain) can each be switched off by name, which is how the ablation runner (`f1sim report ablation`, P6-09) measures what each one is worth. Runs are seeded and reproducible. The budget is 10,000 runs of one race in under a minute on a laptop; the measured time is about 5 s, so Numba has not been needed. Property tests check a valid ordering every lap, non-negative gaps, and every car finishing or classified DNF.

---

## 5. A race weekend at runtime

```mermaid
sequenceDiagram
  participant S as Schedule (GitHub Actions)
  participant D as Data store
  participant M as Models
  participant E as Engine
  participant P as Published site
  Note over S: FP1, FP2, FP3 / Sprint
  loop after each session
    S->>D: sync session (new snapshot)
    S->>M: update pace posterior from cache
  end
  Note over S: Qualifying ends → DATA CUTOFF
  S->>D: sync quali, apply grid penalties
  S->>M: freeze inputs, pull rain probability
  M->>E: posterior draws
  E->>P: commit + publish prediction record
  Note over P: Race: nothing runs, prediction locked
  S->>D: sync official result
  S->>P: score (Brier, RPS, log loss), update scoreboard + calibration
```

On a sprint weekend there is one practice session, so the pace prior stays wider and sprint laps carry more weight.

---

## 6. Frontend

A static React + TypeScript app (Vite, pnpm) in `frontend/`, deployed to GitHub Pages next to the committed prediction JSON (ADR-0004). It follows Apple's Human Interface Guidelines; the rules are in `frontend/DESIGN.md`.

```mermaid
flowchart LR
  SCHEMA[schemas/prediction-record.v1] -->|validates| PUB[Publisher writes predictions/*.json]
  SCHEMA -->|pnpm gen:types| TYPES[frontend/src/types]
  PUB --> PAGES[GitHub Pages]
  TYPES --> APP[React app<br/>Race · Season · Calibration · About]
  APP --> PAGES
```

- **One schema, two consumers.** The backend validates every record against the JSON Schema; the frontend generates its TypeScript types from the same file, so they cannot drift.
- **Design system.** `src/design/tokens.css` holds the Dynamic Type scale, semantic light/dark colours modelled on iOS system colours, a 4-pt spacing grid, translucent materials and motion that respects reduced-motion. Components use only tokens.
- **Navigation.** Tab bar on phones, sidebar on iPad and Mac widths; large titles; inset grouped lists; segmented controls for Win / Podium / Points.
- **Licensing.** SF Pro and SF Symbols are licensed for Apple platforms only, so the app uses the system font stack (SF Pro on Apple devices) and the open-source Lucide icons. No F1 or team marks.
- **Quality.** ESLint, Prettier, strict TypeScript, Vitest + Testing Library, Playwright smoke tests on desktop Safari and iPhone viewports.

---

## 7. Running it: Docker Compose

```mermaid
flowchart LR
  B[Browser] -->|127.0.0.1:8080| WEB[web · nginx<br/>static frontend build]
  WEB -->|/api/* proxied| API[api · FastAPI + uvicorn<br/>read-only]
  API -->|reads| P[(predictions/<br/>read-only mount)]
  B -.->|127.0.0.1:8000/docs| API
```

| File | Purpose |
|---|---|
| `compose.yaml` | Production-like local stack: `api` on :8000, `web` on :8080, both published on 127.0.0.1 only; `web` waits until `api` is healthy. `SHPEED_API_PORT`, `SHPEED_WEB_PORT` and `SHPEED_PREDICTIONS` change the host ports and the mounted predictions folder |
| `compose.dev.yaml` | Override for development: uvicorn `--reload` with `src/` mounted, Vite dev server on :8080 (same port as production, so no override tags) with `frontend/` mounted; polling on for Windows/macOS bind mounts |
| `docker/api.Dockerfile` | Multi-stage: `build` (uv 0.13, frozen lockfile, `api` extra only, JSON Schemas bundled into the wheel, long HTTP timeout for large wheels) → `runtime` (slim, non-root uid 10001, health check, forwarded headers trusted only from localhost) and `dev` |
| `docker/web.Dockerfile` | Multi-stage: `deps` (pnpm, frozen lockfile, IPv4-first DNS for slow networks) → `build` (Vite, `VITE_API_URL=/api`) → `runtime` (unprivileged nginx on :8080, health check on `/healthz`) and `dev` |
| `docker/nginx.conf` | SPA fallback, `/api` proxy, one-year caching for hashed assets, no-cache for `index.html`, security headers (CSP, nosniff, frame deny) |

Both runtime containers run read-only with a tmpfs `/tmp`, and the API mounts `predictions/` read-only, matching its read-only design. The same frontend build works in two modes: with `VITE_API_URL` set it reads from the API (Docker); without it, from static files (GitHub Pages). CI builds both images, starts the stack and smoke-tests it.

The data pipeline (`f1sim data sync`, `predict`) is not a service: it runs as a CLI job, on a schedule in GitHub Actions or locally with `uv run`.

---

## 8. Where the race variables land

| Component | Variables it absorbs | Phase |
|---|---|---|
| Pace model | team pace and development drift, car–circuit fit, engine supplier, 2026 energy deployment, driver vs teammate, quali vs race pace, consistency, fuel load, track evolution | P3 |
| Tyres & pit loss | compound, degradation, the cliff, warm-up, track temperature, abrasiveness, pit-lane loss, team stop times | P4 |
| Strategy | stop count and timing, starting tyre, sets left, mandatory compound rule, team habits | P4 |
| Overtaking & dynamics | overtaking difficulty, racecraft, dirty air, DRS (to 2025) vs Overtake Mode and active aero (2026), straight-line speed, traffic, defending | P5 |
| Starting state | grid after penalties, pit-lane starts, grid side | P5 |
| Event hazards | safety car, VSC, red flag, mechanical and accident DNFs, lap 1, in-race penalties, rain regime | P6 |
| Left out | setup, fuel and battery state (latent), fatigue, home race, contract news | — |

---

## 9. Decisions

| # | Decision | Why |
|---|---|---|
| D1 · ADR-0001 | Raw data stays on the machine | Fetched by code and cached locally; only derived predictions are published, which handles licensing risk |
| D2 | One predict path, two callers | Backtester and live run share the pipeline, so backtest scores describe the live system |
| D3 | Rules live in config | `configs/rules/<season>.yaml`; the 2026 reset is a data change, not a code change |
| D4 | Models hand over draws | The engine samples posteriors, so model uncertainty flows into the matrix |
| D5 | Fitted state is cached | Weekend updates resume from the posterior saved after the last race weekend; the Kalman filter makes each session update exact and fast (ADR-0003, ADR-0006) |
| D6 | Components earn their place | Merge only if it beats Plackett–Luce on RPS; keep only if the ablation says so |
| D7 · ADR-0002 | Transactional store on DuckLake | Atomic syncs and snapshot-pinned reads; any forecast can be replayed |
| D8 | Core owns the interfaces | Heavy libraries live behind small ports; swapping one touches one adapter |
| D9 · ADR-0004 | React + TypeScript + Vite frontend on Apple HIG | Static app on Pages; types generated from the shared schema |
| D10 · ADR-0008 | Cumulative-time race state, passes resolved in start-of-lap order | Track position matters after lap 1; each mechanic is its own LapStep |
| D11 · ADR-0011 | Forecasts lock at lights out | A forecast can follow late grid news until the race starts, re-runs are no-ops, and the scoreboard never sees hindsight |

---

## 10. Prediction record (schema v1)

```jsonc
// predictions/2027/01.json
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
    { "driver_id": "...", "p_position": [0.31, 0.22, 0.14], "p_dnf": 0.06 }  // p_position has 22 values summing to 1
  ],
  "score": null  // filled by the scoring run: brier_win, brier_podium, brier_top10,
                 // log_loss, rps, scored_at and positions (official finish per driver)
}
```

Probabilities are stored to eight decimals. Records are published under the lights-out lock
(ADR-0011): replaced before the race if new data changes the forecast, untouched by a re-run
that gives the same probabilities, and frozen after lights out except for the score.
`predictions/index.json` (`schemas/predictions-index.v1.schema.json`) is rebuilt from the
records on every publish: every race with its score, plus calibration bins for win, podium
and points pooled over every scored race. The static site reads it for the Season and
Calibration screens; the API serves it at `/predictions/index`.

---

## 11. Engineering practices

| Area | Practice |
|---|---|
| Testing | Unit; property tests (hypothesis) on matrix and race-state invariants; one contract suite per port; integration on recorded fixtures with the network blocked; backtest regression and performance benchmark for model/engine PRs |
| CI gates | gitleaks, Ruff, Pylint 10/10, 100-character lines, strict pyright, import-linter, 85% coverage on core, pip-audit, package build checks, frontend lint/types/tests/build, Playwright e2e, Docker build and smoke test, RPS regression gate. Meant to be required on a protected main; `main` is not yet protected and Actions runs are currently refused (see the ROADMAP audit) |
| Workflow | Trunk-based; branches like `feat/P1-02-fastf1-adapter`; Conventional Commit PR titles with the feature ID; squash merges; PR template with the definition of done |
| Decisions | ADRs for anything hard to undo (ADR-0001 raw data, ADR-0002 DuckLake, ADR-0003 inference backend) |
| Reproducibility | uv lockfile, seeded RNG, snapshot ID + model version + git commit on every output |
| Releases | SemVer, keep-a-changelog, tags build the release, Docker image and PyPI package (trusted publishing) |
| Observability | structlog JSON with run_id, per-stage timings, alert when a race-weekend run fails twice |
| Security | No secrets in repo (gitleaks in CI and pre-commit), actions pinned to commit SHAs, least-privilege workflow permissions, Dependabot, pip-audit and pnpm audit, non-root read-only containers on 127.0.0.1, read-only API |
| Tracking | Feature IDs from `ROADMAP.md` run through branch, PR, commit and changelog |

---

## 12. Stack

Python 3.12 · uv · FastF1 · Jolpica-F1 · DuckLake (DuckDB + Parquet) · pandera · statsmodels · NumPyro (JAX) · NumPy (Numba if needed) · pytest + hypothesis · ruff · pyright · import-linter · FastAPI · Docker · GitHub Actions · GitHub Pages · mkdocs-material · PyPI · React · TypeScript · Vite · pnpm · Vitest · Playwright · Docker Compose · nginx

## 13. Open questions

- **Where does the API run in production?** Locally it runs in Docker Compose. Publicly, the Pages site can serve the committed JSON on its own, so hosting the API is optional (a small container host if wanted).
- **PyMC or NumPyro?** Decided: NumPyro on the exact marginal likelihood, with the Kalman filter for weekend updates (ADR-0003).
- **OpenF1 as a second source?** Add if FastF1 reliability becomes a problem; otherwise it waits for the in-race stretch goal.
- **Historical odds?** Optional market benchmark if a clean source turns up.

---

*Unofficial project, not affiliated with Formula 1.*
