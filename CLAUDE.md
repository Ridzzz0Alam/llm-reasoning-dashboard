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
- **Category names change between releases.** `app.py` reads them from `data/meta.json`. Code that assumes a specific category (`long_agentic`, `coding`, `reasoning` in the table and parallel coordinates) should be checked after a refresh.
