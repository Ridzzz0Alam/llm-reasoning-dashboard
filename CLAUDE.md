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
- **Multi-release support.** The release dropdown, the trend chart and `data_prep.py --history N` read cached releases from `data/raw/`. `app.py` loads every cached release into `RELEASE_CACHE` at startup and silently skips any that fail to load.
- **Category names change between releases.** `app.py` reads them from `data/meta.json`. Code that assumes a specific category (`long_agentic`, `coding`, `reasoning` in the table and parallel coordinates) should be checked after a refresh.

## Known issues / next steps (reviewed 2026-12-07)
1. **`--history` never loads older releases.** Releases 20261014 and 20261025 have no `llm_time.csv`. `fetch_release()` raises on the 404, so it never writes `model_meta.json` and leaves a partial folder. `list_cached_releases()` requires all four files, so `app.py` ignores those releases.
   - Fix: make `cost.csv` and `llm_time.csv` optional in `fetch_release()`, `list_cached_releases()` and `build_from_raw()`, with time set to NaN when the file is missing. Write `model_meta.json` even when the optional files are absent.
   - Tested in a scratch copy: with those files optional, both older releases load and pass the smoke test.
2. **Dropdowns ignore the selected release.** The Provider, Effort and Head-to-Head options and the cost/time slider limits come from the default release only. Older releases share no model names with 20261106, so Head-to-Head goes blank with no message. These need callbacks keyed on `release-select`.
3. **No time data for older releases.** Time charts, the Fast preset and the time limit show nothing, and there is no message saying why.
4. **Router cost estimate is rough.** `update_workload_simulator` prices each category with the model's average `cost_per_task`, although agentic tasks cost far more than short reasoning questions.
5. **Trend panel subtitle** says it tracks median cost, but that line is not plotted.
6. **Head-to-Head axis labels:** `update_radar` pairs `rel_cat_keys` with `rel_meta["categories"]` by position, which would mislabel axes if a release lacked a category.

The smoke test currently passes (87 calls), but it only exercises the default release. When fixing item 1 or 2, also run it with `release-select` set to each cached release.
