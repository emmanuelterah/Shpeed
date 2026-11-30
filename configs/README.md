# Configuration

Rules and reference data that change by season live here, so code does not have to (open/closed principle).

- `rules/` one YAML file per season, validated by a schema at load time (P4-06); copy
  `_template.yaml` to add a season
- Circuit lengths and speed-cluster bands (P3-06) and engine suppliers by team and season
  (P3-08) ship inside the package, in `src/f1sim/resources/`, so they load after
  `pip install`.
- `pace_hyper.json` is written by `f1sim pace fit`: the fitted pace-model hyperparameters,
  with diagnostics and provenance. Commit it so forecasts and backtests are reproducible.
- `tyre_model.json` is written by `f1sim tyres fit`: the fitted degradation curves, warm-up
  penalties, pit loss and stop times (P4-01 to P4-05). Commit it for reproducible strategies.
- `natural-experiments.yaml` declares the regulation resets the recovery study can run
  (`f1sim report recovery --experiment <id>`, P7-01). An entry with a `snapshot` is runnable;
  one without is declared but its data is not synced yet.
- `mappings/` notes on canonical driver, team and event IDs and the team lineage (P1-05,
  P1-06); the lineage table itself ships in `src/f1sim/resources/team_lineage.yaml`.
