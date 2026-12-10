# LLM Reasoning & Test-Time Compute Dashboard

A Plotly Dash dashboard comparing current LLMs on accuracy vs. test-time compute (cost, time and output tokens per task), using live data from LiveBench (livebench.ai).

## Layout
- `data_prep.py`: fetches the newest LiveBench release and builds the processed data. It falls back to the cached copy in `data/raw/` when offline.
- `app.py`: the Dash app. It loads `data/processed_models.csv`, `data/processed_categories.csv` and `data/meta.json`.
- `assets/style.css`: the dark editorial theme.
- `tests/smoke_test.py`: fires every callback in-process. Run it after any change.
- `.claude/agents/`: `data-refresher` (pull the latest data and report changes) and `dashboard-tester` (test and diagnose).

## Commands (Windows; use `venv/bin/python` on macOS/Linux)
- `venv/Scripts/python data_prep.py` fetches the newest release. Options: `--release YYYYMMDD`, `--offline`.
- `venv/Scripts/python app.py` serves the app at http://127.0.0.1:8050.
- `venv/Scripts/python tests/smoke_test.py` runs the smoke test (exit 0 = pass).

## Things that are not obvious
- **Python 3.14 environment.** The packages are pinned in `requirements.txt` to versions with 3.14 wheels: Dash 3.4.0, pandas 2.3.3, numpy 2.3.5. Dash 2.x crashes on 3.14 because it uses `pkgutil.find_loader`. The code needs Python 3.10 or newer.
- **How LiveBench is read.** The data files are plain downloads from `livebench.ai/data/<YYYYMMDD>/` (`table.csv`, `categories.json`, `cost.csv`, `llm_time.csv`). The release list and model metadata (display name, organization, `openweight`) are parsed out of the site's JS bundle. That parsing is the fragile part if LiveBench redesigns its site.
- **Metrics mirror LiveBench's own definitions:**
  - overall score: category scores weighted by `_overall_weights` in `categories.json`;
  - cost per task: sum of category costs ÷ sum of `nq_*` question counts;
  - time per task: mean of the per-task LLM-call seconds over the 5 agentic categories, shown in minutes.
- **Open vs. closed, not reasoning vs. standard.** Every model on the current leaderboard is a reasoning model, so the dashboard compares Closed API with Open Weights. The original version compared reasoning with standard models, using typed-in illustrative data.
- **Multi-release support.** The release dropdown, the trend chart and `data_prep.py --history N` read cached releases from `data/raw/`. `app.py` loads every cached release into `RELEASE_CACHE` at startup and silently skips any that fail to load. A release counts as cached when it has `table.csv`, `categories.json` and `model_meta.json`; `cost.csv` and `llm_time.csv` are optional (20261014 and 20261025 have no `llm_time.csv`), and the metrics they feed are NaN when missing (`meta["has_cost"]`, `meta["has_time"]`).
- **Per-release controls.** Provider/Effort/Head-to-Head options, slider limits and preset thresholds come from `get_release_controls(release_id)` in `app.py`. `sync_controls_to_release` rebuilds them when `release-select` changes, keeping selections that still exist. The `ALL_*`/`MAX_*` globals only seed the initial layout.
- **Category names change between releases.** `app.py` reads them from `data/meta.json`. Code that assumes a specific category (`long_agentic`, `coding`, `reasoning` in the table and parallel coordinates) should be checked after a refresh.

- **Missing metrics per release.** When a release has no time (or cost) data, `release_notice()` shows a "DATA GAP" banner, the matching slider and preset are disabled, the scatter plot says the metric has no data, and the simulator ignores the Max Min/Task guardrail with a note. Parallel-coordinates axes with no values are dropped (`parcoords_axes()`), and brush indices are mapped through the same list.
- **Workload costs.** `data_prep.py` writes `cat_cost_<category>` (category $ ÷ that category's questions). The simulator prices a workload with `workload_cost_per_task()` (each category's own cost per task, weighted by the mix) for both the single-model cards and the hybrid router, falling back to the average `cost_per_task` when a category has no cost data.

## Known issues / next steps (reviewed 2026-12-10)
None open. The smoke test passes (173 calls) and covers every cached release: it switches `release-select` to each one, checks the rebuilt controls and the data-gap notice, fires every callback with them, and checks workload cost ordering and radar labels.
