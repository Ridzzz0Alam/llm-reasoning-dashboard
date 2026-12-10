# Reasoning Models & Test-Time Compute Trade-Offs

An interactive dashboard for comparing current LLMs on **accuracy vs. test-time compute**: what each model costs per task, how long it spends in LLM calls, and how many output ("thinking") tokens it uses. The data is fetched live from the latest [LiveBench](https://livebench.ai) release.

## Analytical Questions Addressed
1. **Efficiency frontier:** Which models sit on the Pareto frontier for *score vs. cost per task* and *score vs. time per task*?
2. **Open weights vs. closed APIs:** In which task categories do open-weight models trail closed APIs, and by how much?
3. **Where the money goes:** How is each model's measured cost split across categories (agentic, coding, research, ...)?
4. **Workload fit:** Which models rank best for a given workload mix, and what would they cost per month?

## Data Source & Preparation (`data_prep.py`)
- **LiveBench (`livebench.ai`):** category scores, cost and LLM-call time measured while running each model, token prices, and model metadata (name, organization, open-weight status).
- `data_prep.py` finds the newest release, downloads it to `data/raw/livebench_<release>/`, and builds `data/processed_models.csv`, `data/processed_categories.csv` and `data/meta.json`.
- Metrics follow LiveBench's own definitions:
  - **Overall score:** weighted mean of category scores (weights published with each release).
  - **Cost per task:** total $ spent ÷ total questions.
  - **Cost per successful task:** cost per task ÷ overall score × 100.
  - **Time per task:** mean minutes in LLM calls per task over the agentic categories.
  - **Workload cost (simulator):** each category priced at its own measured cost per task, weighted by the workload mix.
- If the network is unavailable, the pipeline falls back to the most recent cached release.

Note: every model on the current leaderboard is a reasoning model, so the dashboard compares models by how much test-time compute they spend rather than "reasoning vs. standard".

## Tech Stack
- **Plotly** + **Dash** + **Dash Bootstrap Components**
- **Pandas & NumPy** for data preparation
- Requires Python 3.10+ (tested on 3.14)

## How to Run
```bash
python -m venv venv
venv\Scripts\activate              # macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python data_prep.py                # fetches the newest LiveBench release
python app.py                      # launches at http://127.0.0.1:8050
```

`data_prep.py` options:
- `--release 20261106` fetches a specific release (YYYYMMDD).
- `--offline` rebuilds from the cached raw data without any network access.
- `--history 3` also caches the 3 newest releases, so you can switch between them in the release dropdown and see the trend chart. Older releases may lack timing data, in which case time metrics are blank for them.

Re-run `python data_prep.py` whenever you want the latest data, then restart `app.py`.
