"""
Data Preparation Pipeline: Reasoning Models & Test-Time Compute Trade-Offs

Source: LiveBench (livebench.ai), fetched live.
  - table.csv        category scores per model (0-100)
  - categories.json  category list + weights used for the overall score
  - cost.csv         $ spent per category, question counts, token prices, output tokens
  - llm_time.csv     mean seconds spent in LLM calls per task, per category
  - model metadata   display name, organization, open-weight flag (from the site's JS bundle)

Usage:
  python data_prep.py                    # fetch the newest LiveBench release
  python data_prep.py --release 20261106 # fetch a specific release
  python data_prep.py --offline          # rebuild from the last downloaded release

Raw downloads are cached in data/raw/livebench_<release>/ so the dashboard keeps
working without network access.
"""

import argparse
import json
import os
import re
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
META_PATH = os.path.join(DATA_DIR, "meta.json")
PROCESSED_MODELS_PATH = os.path.join(DATA_DIR, "processed_models.csv")
PROCESSED_CATS_PATH = os.path.join(DATA_DIR, "processed_categories.csv")

LIVEBENCH_URL = "https://livebench.ai"
# Scores and categories are needed to build a release; cost and timing data are
# missing from some older releases, so the dashboard treats them as optional.
REQUIRED_FILES = ["table.csv", "categories.json"]
OPTIONAL_FILES = ["cost.csv", "llm_time.csv"]
RELEASE_FILES = REQUIRED_FILES + OPTIONAL_FILES
USER_AGENT = "Mozilla/5.0 (compatible; llm-reasoning-dashboard/2.0)"

# LiveBench averages inference time over the agentic categories only.
AGENTIC_CATEGORIES = ["design", "research", "browser", "coding", "long_agentic"]

# Display order and labels for the category columns.
CATEGORY_LABELS = {
    "long_agentic": "Long Agentic",
    "reasoning": "Reasoning",
    "coding": "Coding",
    "browser": "Browser",
    "data_analysis": "Data Analysis",
    "research": "Research",
    "design": "Design",
}


# --------------------------------------------------------------------------
# Fetching
# --------------------------------------------------------------------------

def _get(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def _fetch_site_bundle() -> str:
    """Download the livebench.ai JS bundle, which holds the release list and model metadata."""
    html = _get(LIVEBENCH_URL + "/").decode("utf-8", "replace")
    match = re.search(r'src="\.?(/static/js/main\.[0-9a-f]+\.js)"', html)
    if not match:
        raise RuntimeError("Could not locate the LiveBench JS bundle on livebench.ai.")
    return _get(LIVEBENCH_URL + match.group(1)).decode("utf-8", "replace")


def find_all_releases(bundle: str) -> list[str]:
    """Return all 8-digit release ids (YYYYMMDD) listed in the bundle, sorted newest first."""
    ids = set()
    for arr in re.findall(r'\[(?:"\d{8}",?)+\]', bundle):
        ids.update(re.findall(r'"(\d{8})"', arr))
    if not ids:
        raise RuntimeError("Could not find any LiveBench release ids in the site bundle.")
    return sorted(ids, reverse=True)


def find_latest_release(bundle: str) -> str:
    """Release ids are 8-digit dates (YYYYMMDD) listed in arrays in the bundle; take the newest."""
    return find_all_releases(bundle)[0]


def parse_model_metadata(bundle: str, model_ids) -> dict:
    """Extract displayName / organization / openweight / effort for each model id."""
    meta = {}
    for mid in model_ids:
        pattern = r'(?<=[,{])(?:"' + re.escape(mid) + r'"|' + re.escape(mid) + r')\s*:\s*\{([^{}]*)\}'
        match = re.search(pattern, bundle)
        if not match:
            continue
        body = match.group(1)

        def field(name):
            m = re.search(name + r':"([^"]*)"', body)
            return m.group(1) if m else None

        meta[mid] = {
            "display_name": field("displayName"),
            "organization": field("organization"),
            "effort": field("effort"),
            "open_weight": bool(re.search(r"openweight:!0", body)),
        }
    return meta


def fetch_release(release: str | None = None) -> str:
    """Download a release (newest by default) into data/raw/livebench_<release>/. Returns the release id."""
    print("Fetching LiveBench site bundle...")
    bundle = _fetch_site_bundle()
    release = release or find_latest_release(bundle)
    out_dir = os.path.join(RAW_DIR, f"livebench_{release}")
    os.makedirs(out_dir, exist_ok=True)

    for name in RELEASE_FILES:
        url = f"{LIVEBENCH_URL}/data/{release}/{name}"
        path = os.path.join(out_dir, name)
        print(f"  downloading {url}")
        try:
            content = _get(url)
            if content.lstrip().startswith(b"<"):
                raise RuntimeError(f"{url} returned HTML, not data (release '{release}' may not exist).")
        except (urllib.error.HTTPError, RuntimeError) as exc:
            if name in REQUIRED_FILES:
                raise
            print(f"  {name} not available for {release} ({exc}); continuing without it.")
            if os.path.exists(path):
                os.remove(path)  # don't keep a stale copy from an earlier fetch
            continue
        with open(path, "wb") as f:
            f.write(content)

    model_ids = pd.read_csv(os.path.join(out_dir, "table.csv"))["model"].tolist()
    meta = parse_model_metadata(bundle, model_ids)
    with open(os.path.join(out_dir, "model_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=1)

    with open(os.path.join(out_dir, "fetched_at.txt"), "w") as f:
        f.write(datetime.now(timezone.utc).isoformat(timespec="seconds"))
    return release


def list_cached_releases() -> list[str]:
    """Return all cached release ids in data/raw/, sorted newest first.

    A release counts as cached once its required files and model_meta.json exist.
    fetch_release writes model_meta.json after the downloads, so a folder left
    half-written by a failed fetch is skipped. cost.csv and llm_time.csv are optional.
    """
    if not os.path.isdir(RAW_DIR):
        return []
    releases = [
        d.split("_", 1)[1] for d in os.listdir(RAW_DIR)
        if d.startswith("livebench_")
        and all(os.path.exists(os.path.join(RAW_DIR, d, f)) for f in REQUIRED_FILES + ["model_meta.json"])
    ]
    return sorted(releases, reverse=True)


def latest_cached_release() -> str | None:
    releases = list_cached_releases()
    return releases[0] if releases else None


# --------------------------------------------------------------------------
# Processing
# --------------------------------------------------------------------------

def compute_pareto_frontier(df: pd.DataFrame, x_col: str, y_col: str) -> pd.Series:
    """
    Identify Pareto-optimal models: minimizing x_col (e.g., cost or time)
    while maximizing y_col (score). Rows with a missing x or y are never optimal.
    """
    valid = df.dropna(subset=[x_col, y_col])
    sorted_df = valid.sort_values(by=[x_col, y_col], ascending=[True, False])
    is_pareto = pd.Series(False, index=df.index)
    max_y = -np.inf
    for idx, row in sorted_df.iterrows():
        if row[y_col] > max_y:
            is_pareto.loc[idx] = True
            max_y = row[y_col]
    return is_pareto


def release_label(release: str) -> str:
    return f"{release[:4]}-{release[4:6]}-{release[6:8]}"


def build_from_raw(release: str, write_outputs: bool = True):
    raw = os.path.join(RAW_DIR, f"livebench_{release}")
    scores = pd.read_csv(os.path.join(raw, "table.csv"))
    # Optional files: older releases lack them, and their metrics are then NaN.
    cost_path = os.path.join(raw, "cost.csv")
    time_path = os.path.join(raw, "llm_time.csv")
    cost = pd.read_csv(cost_path) if os.path.exists(cost_path) else pd.DataFrame(columns=["model"])
    times = pd.read_csv(time_path) if os.path.exists(time_path) else pd.DataFrame(columns=["model"])
    with open(os.path.join(raw, "categories.json"), encoding="utf-8") as f:
        categories = json.load(f)
    meta_path = os.path.join(raw, "model_meta.json")
    model_meta = {}
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            model_meta = json.load(f)

    # Category columns present in this release, in display order.
    weights = categories.get("_overall_weights", {})
    cat_cols, cat_weights = [], {}
    for label, cols in categories.items():
        if label.startswith("_"):
            continue
        for col in cols:
            if col in scores.columns:
                cat_cols.append(col)
                cat_weights[col] = float(weights.get(label, 1.0))
    order = list(CATEGORY_LABELS)
    cat_cols.sort(key=lambda c: order.index(c) if c in order else len(order))
    labels = {c: CATEGORY_LABELS.get(c, c.replace("_", " ").title()) for c in cat_cols}

    df = scores[["model"] + cat_cols].rename(columns={"model": "model_id"})

    # Metadata (fall back to the raw id when the site has no entry).
    def meta_for(mid, key, default):
        return (model_meta.get(mid) or {}).get(key) or default

    df["model_name"] = df["model_id"].map(lambda m: meta_for(m, "display_name", m))
    df["provider"] = df["model_id"].map(lambda m: meta_for(m, "organization", "Unknown"))
    df["effort"] = df["model_id"].map(lambda m: meta_for(m, "effort", "—"))
    df["access_type"] = df["model_id"].map(
        lambda m: "Open Weights" if (model_meta.get(m) or {}).get("open_weight") else "Closed API"
    )
    # Two release entries can share a display name (e.g. a quantized variant); keep names unique.
    dup = df["model_name"].duplicated(keep=False)
    df.loc[dup, "model_name"] = df.loc[dup, "model_name"] + " (" + df.loc[dup, "model_id"] + ")"

    # Overall score: weighted mean of categories, as on livebench.ai.
    w = pd.Series(cat_weights)
    df["global_score"] = (
        df[cat_cols].mul(w).sum(axis=1, min_count=1) / df[cat_cols].notna().mul(w).sum(axis=1)
    ).round(2)

    # Cost per task: total $ across categories / total questions (LiveBench's definition).
    c = cost.rename(columns={"model": "model_id"}).set_index("model_id")
    cost_cats = [col for col in cat_cols if col in c.columns and f"nq_{col}" in c.columns]
    total_q = c[[f"nq_{col}" for col in cost_cats]].sum(axis=1)
    cost_df = pd.DataFrame(index=c.index)
    cost_df["cost_per_task"] = (c[cost_cats].sum(axis=1) / total_q) if cost_cats else np.nan
    for col in cost_cats:
        # Each category's share of cost_per_task (these sum to cost_per_task).
        cost_df[f"cost_share_{col}"] = c[col] / total_q
        # What one task in this category costs; used to price a workload mix.
        nq = c[f"nq_{col}"]
        cost_df[f"cat_cost_{col}"] = c[col] / nq.where(nq > 0)
    for src, dst in [
        ("input_price_per_million", "input_price_1m"),
        ("output_price_per_million", "output_price_1m"),
        ("avg_output_tokens", "avg_output_tokens"),
    ]:
        cost_df[dst] = c[src] if src in c.columns else np.nan
    df = df.merge(cost_df, left_on="model_id", right_index=True, how="left")

    # Inference time per task: mean over agentic categories with data, in minutes.
    t = times.rename(columns={"model": "model_id"}).set_index("model_id")
    agentic = [col for col in AGENTIC_CATEGORIES if col in t.columns]
    time_df = pd.DataFrame(index=t.index)
    time_df["time_per_task_min"] = (t[agentic].mean(axis=1, skipna=True) / 60.0) if agentic else np.nan
    df = df.merge(time_df, left_on="model_id", right_index=True, how="left")

    # Derived metrics.
    df["blended_price_1m"] = ((3 * df["input_price_1m"] + df["output_price_1m"]) / 4.0).round(3)
    df["cost_per_success"] = (df["cost_per_task"] / df["global_score"] * 100).round(4)
    df["cost_per_task"] = df["cost_per_task"].round(4)
    df["time_per_task_min"] = df["time_per_task_min"].round(2)
    df["score_per_dollar"] = (df["global_score"] / df["cost_per_task"]).round(1)

    df["pareto_cost"] = compute_pareto_frontier(df, "cost_per_task", "global_score")
    df["pareto_speed"] = compute_pareto_frontier(df, "time_per_task_min", "global_score")

    df = df.sort_values("global_score", ascending=False).reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)

    front = [
        "rank", "model_id", "model_name", "provider", "access_type", "effort", "global_score",
    ]
    rest = [col for col in df.columns if col not in front and col not in cat_cols]
    df = df[front + cat_cols + rest]
    if write_outputs:
        df.to_csv(PROCESSED_MODELS_PATH, index=False)

    df_long = df.melt(
        id_vars=["model_name", "provider", "access_type", "cost_per_task", "time_per_task_min"],
        value_vars=cat_cols,
        var_name="category_key",
        value_name="score",
    )
    df_long["category"] = df_long["category_key"].map(labels)
    if write_outputs:
        df_long.to_csv(PROCESSED_CATS_PATH, index=False)

    fetched_at = None
    fetched_path = os.path.join(raw, "fetched_at.txt")
    if os.path.exists(fetched_path):
        with open(fetched_path) as f:
            fetched_at = f.read().strip()

    meta = {
        "source": "LiveBench (livebench.ai)",
        "release": release,
        "release_date": release_label(release),
        "fetched_at": fetched_at,
        "n_models": int(len(df)),
        "categories": [{"key": col, "label": labels[col], "weight": cat_weights[col]} for col in cat_cols],
        "missing_metadata": sorted(set(df["model_id"]) - set(model_meta)),
        "has_cost": bool(df["cost_per_task"].notna().any()),
        "has_time": bool(df["time_per_task_min"].notna().any()),
    }
    if write_outputs:
        with open(META_PATH, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=1)

        print(f"Pipeline complete: LiveBench release {meta['release_date']}, {len(df)} models.")
        print(f"  - Closed API:   {(df['access_type'] == 'Closed API').sum()}")
        print(f"  - Open Weights: {(df['access_type'] == 'Open Weights').sum()}")
        print(f"  - Pareto-optimal (Cost): {int(df['pareto_cost'].sum())}")
        print(f"  - Pareto-optimal (Time): {int(df['pareto_speed'].sum())}")
        if meta["missing_metadata"]:
            print(f"  - No site metadata for: {', '.join(meta['missing_metadata'])}")
        return df
    return df, df_long, meta


def load_release_frames(release: str):
    """Build (df_models, df_cats, meta) in memory for any cached release."""
    return build_from_raw(release, write_outputs=False)


def run_pipeline(release: str | None = None, offline: bool = False):
    """Fetch the newest (or given) LiveBench release and build the processed datasets.

    Falls back to the most recent cached release when the network is unavailable.
    """
    if not offline:
        try:
            release = fetch_release(release)
        except Exception as exc:  # network errors, site layout changes, ...
            cached = release if release and os.path.isdir(os.path.join(RAW_DIR, f"livebench_{release}")) \
                else latest_cached_release()
            if not cached:
                raise RuntimeError(f"Could not fetch LiveBench data and no cached copy exists: {exc}") from exc
            print(f"Fetch failed ({exc}); using cached release {cached}.", file=sys.stderr)
            release = cached
    else:
        release = release or latest_cached_release()
        if not release:
            raise RuntimeError("No cached LiveBench release found; run without --offline first.")
    return build_from_raw(release)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch LiveBench data and build the dashboard datasets.")
    parser.add_argument("--release", help="Release id (YYYYMMDD). Defaults to the newest one.")
    parser.add_argument("--history", type=int, default=0, help="Fetch the N newest releases into data/raw/ for trend charts.")
    parser.add_argument("--offline", action="store_true", help="Rebuild from the cached raw data only.")
    args = parser.parse_args()
    if args.history and not args.offline:
        bundle = _fetch_site_bundle()
        for rel in find_all_releases(bundle)[: args.history]:
            try:
                fetch_release(rel)
            except Exception as exc:
                print(f"Skipping release {rel}: {exc}", file=sys.stderr)
    run_pipeline(release=args.release, offline=args.offline)
