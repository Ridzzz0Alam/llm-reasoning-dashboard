import json
import os
from urllib.parse import parse_qs, urlencode

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html, no_update
import dash_bootstrap_components as dbc

import data_prep

if not all(os.path.exists(p) for p in (data_prep.PROCESSED_MODELS_PATH, data_prep.PROCESSED_CATS_PATH, data_prep.META_PATH)):
    data_prep.run_pipeline()

df_models = pd.read_csv(data_prep.PROCESSED_MODELS_PATH)
df_cats = pd.read_csv(data_prep.PROCESSED_CATS_PATH)
with open(data_prep.META_PATH, encoding="utf-8") as f:
    META = json.load(f)

DEFAULT_RELEASE = META["release"]
CACHED_RELEASES = data_prep.list_cached_releases() or [DEFAULT_RELEASE]
RELEASE_CACHE = {DEFAULT_RELEASE: (df_models, df_cats, META)}
for _rel in CACHED_RELEASES:
    if _rel not in RELEASE_CACHE:
        try:
            RELEASE_CACHE[_rel] = data_prep.load_release_frames(_rel)
        except Exception:
            continue
CACHED_RELEASES = sorted(RELEASE_CACHE.keys(), reverse=True)


def get_release_data(release_id=None):
    rel = release_id if release_id in RELEASE_CACHE else DEFAULT_RELEASE
    return RELEASE_CACHE[rel]

RELEASE_DATE = META["release_date"]
CATEGORIES = [(c["key"], c["label"]) for c in META["categories"]]
CAT_KEYS = [k for k, _ in CATEGORIES]
CAT_LABELS = dict(CATEGORIES)
SHORT_LABELS = {
    "long_agentic": "Agentic", "reasoning": "Reasoning", "coding": "Coding", "browser": "Browser",
    "data_analysis": "Data", "research": "Research", "design": "Design",
}

# High-contrast, restrained semantic palette
ACCESS_COLORS = {
    "Closed API": "#f59e0b",    # Warm Amber
    "Open Weights": "#38bdf8",  # Crisp Sky
}
RADAR_PALETTE = ["#f59e0b", "#38bdf8", "#10b981", "#f43f5e"]
CATEGORY_PALETTE = ["#f59e0b", "#38bdf8", "#10b981", "#f43f5e", "#a78bfa", "#facc15", "#fb923c"]

PARCOORDS_AXES = [
    ("global_score", "Overall"),
    ("long_agentic", "Long Agentic"),
    ("coding", "Coding"),
    ("reasoning", "Reasoning"),
    ("time_per_task_min", "Min / Task"),
    ("cost_per_task", "$ / Task"),
]
PARCOORDS_AXES = [(c, l) for c, l in PARCOORDS_AXES if c in df_models.columns]


def _profile(weights):
    """Keep only categories present in this release and renormalize to 1."""
    w = {k: v for k, v in weights.items() if k in CAT_KEYS}
    total = sum(w.values()) or 1.0
    return {k: v / total for k, v in w.items()}


WORKLOAD_PROFILES = {
    "balanced": {
        "label": "Balanced (LiveBench weights)",
        "weights": _profile({c["key"]: c["weight"] for c in META["categories"]}),
    },
    "agentic": {
        "label": "Autonomous Agents",
        "weights": _profile({"long_agentic": 0.45, "browser": 0.20, "coding": 0.20, "research": 0.10, "reasoning": 0.05}),
    },
    "coding": {
        "label": "Software Engineering",
        "weights": _profile({"coding": 0.50, "long_agentic": 0.20, "reasoning": 0.15, "design": 0.10, "data_analysis": 0.05}),
    },
    "research": {
        "label": "Research & Analysis",
        "weights": _profile({"research": 0.40, "reasoning": 0.25, "data_analysis": 0.25, "browser": 0.10}),
    },
    "design": {
        "label": "Product & Front-End Design",
        "weights": _profile({"design": 0.55, "coding": 0.30, "reasoning": 0.15}),
    },
}

def _default_radar_models(models):
    """Top model overall, top open-weight model, and the cheapest cost-frontier model."""
    if models.empty:
        return []
    picks = [models.iloc[0]["model_name"]]
    open_df = models[models["access_type"] == "Open Weights"]
    if not open_df.empty and open_df.iloc[0]["model_name"] not in picks:
        picks.append(open_df.iloc[0]["model_name"])
    frontier = models[models["pareto_cost"].astype(bool)].sort_values("cost_per_task")
    for name in frontier["model_name"]:
        if name not in picks:
            picks.append(name)
            break
    return picks


# Fallback slider limits for a release with no cost or time data at all.
FALLBACK_COST_CEIL = 1.0
FALLBACK_TIME_CEIL = 60


def _release_controls(release_id):
    """Filter options, slider limits and preset thresholds for one release."""
    rel_models, _, _ = get_release_data(release_id)
    cost = rel_models["cost_per_task"].dropna()
    time_min = rel_models["time_per_task_min"].dropna()
    max_cost = float(np.ceil(cost.max())) if not cost.empty else FALLBACK_COST_CEIL
    max_time = int(np.ceil(time_min.max() / 10.0) * 10) if not time_min.empty else FALLBACK_TIME_CEIL
    return {
        "providers": sorted(rel_models["provider"].unique()),
        "efforts": sorted(
            [e for e in rel_models["effort"].dropna().unique() if str(e).strip() not in ("", "—")]
        ),
        "model_names": rel_models["model_name"].tolist(),
        "max_cost": max(max_cost, 0.5),
        "max_time": max(max_time, 10),
        # Preset thresholds come from the data: the cheapest / fastest third of models.
        "budget_cost": round(float(cost.quantile(1 / 3)), 2) if not cost.empty else max_cost,
        "fast_time": float(np.ceil(time_min.quantile(1 / 3))) if not time_min.empty else float(max_time),
        "has_time": not time_min.empty,
        "has_cost": not cost.empty,
        "release_date": data_prep.release_label(str(release_id)),
        "radar_defaults": _default_radar_models(rel_models),
    }


RELEASE_CONTROLS = {rel: _release_controls(rel) for rel in RELEASE_CACHE}


def release_notice(ctrl):
    """Banner explaining which metrics the selected release has no data for."""
    missing = [name for name, ok in (("timing", ctrl["has_time"]), ("cost", ctrl["has_cost"])) if not ok]
    if not missing:
        return None
    affected = []
    if not ctrl["has_time"]:
        affected.append("time charts, the Fast preset and time limits")
    if not ctrl["has_cost"]:
        affected.append("cost charts, the Budget preset and cost limits")
    return html.Div(
        [
            html.Span("DATA GAP", className="insight-tag me-2"),
            html.Span(
                f"LiveBench did not publish {' or '.join(missing)} data for release {ctrl['release_date']}, "
                f"so {' and '.join(affected)} are unavailable for it.",
                className="small",
            ),
        ],
        className="text-warning d-flex align-items-center flex-wrap gap-1 mb-2",
    )


def parcoords_axes(rel_models):
    """Parallel-coordinates axes that have at least one value in this release."""
    return [(c, l) for c, l in PARCOORDS_AXES if c in rel_models.columns and rel_models[c].notna().any()]


def workload_cost_per_task(df, weights):
    """Expected $ per task for a workload mix.

    Each category is priced at what the model actually spent per task in that
    category (agentic tasks cost far more than short reasoning questions), then
    weighted by the mix. Falls back to the model's average cost per task where a
    category has no cost data.
    """
    total = pd.Series(0.0, index=df.index)
    for key, w in weights.items():
        col = f"cat_cost_{key}"
        per_cat = df[col] if col in df.columns else pd.Series(np.nan, index=df.index)
        total = total + per_cat.fillna(df["cost_per_task"]) * w
    return total


def get_release_controls(release_id=None):
    return RELEASE_CONTROLS.get(release_id) or RELEASE_CONTROLS[DEFAULT_RELEASE]


def cost_marks(ceil):
    return {v: f"${v:g}" for v in sorted({0.1, round(ceil / 2), ceil}) if v <= ceil}


def time_marks(ceil):
    return {v: f"{v}m" for v in sorted({5, 30, 60, ceil}) if v <= ceil}


def fast_label(ctrl):
    return f"Fast (≤ {ctrl['fast_time']:g} min/task)" if ctrl["has_time"] else "Fast (no time data)"


def budget_label(ctrl):
    return f"Budget (≤ ${ctrl['budget_cost']:g}/task)"


_DEFAULT_CTRL = get_release_controls(DEFAULT_RELEASE)
ALL_PROVIDERS = _DEFAULT_CTRL["providers"]
ALL_EFFORTS = _DEFAULT_CTRL["efforts"]
ALL_MODEL_NAMES = _DEFAULT_CTRL["model_names"]
MAX_COST_CEIL = _DEFAULT_CTRL["max_cost"]
MAX_TIME_CEIL = _DEFAULT_CTRL["max_time"]
BUDGET_COST = _DEFAULT_CTRL["budget_cost"]
FAST_TIME = _DEFAULT_CTRL["fast_time"]
DEFAULT_RADAR_MODELS = _DEFAULT_CTRL["radar_defaults"]

app = Dash(
    __name__,
    external_stylesheets=[dbc.themes.DARKLY],
    title="LLM Reasoning & Test-Time Compute Explorer",
    meta_tags=[{"name": "viewport", "content": "width=device-width, initial-scale=1"}],
)
server = app.server


def base_layout(fig, height=430):
    """Crisp editorial dark Plotly layout with hairline gridlines."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#0d0d10",
        font=dict(family="Inter, -apple-system, sans-serif", color="#d4d4d8", size=12),
        height=height,
        margin=dict(l=48, r=24, t=32, b=44),
        hoverlabel=dict(
            bgcolor="#18181c",
            bordercolor="#32323c",
            font=dict(family="Inter, sans-serif", color="#f4f4f5", size=12),
        ),
        xaxis=dict(
            gridcolor="#1c1c22",
            zerolinecolor="#27272f",
            linecolor="#222228",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#a1a1aa"),
            title_font=dict(size=11, color="#a1a1aa"),
        ),
        yaxis=dict(
            gridcolor="#1c1c22",
            zerolinecolor="#27272f",
            linecolor="#222228",
            tickfont=dict(family="JetBrains Mono, monospace", size=11, color="#a1a1aa"),
            title_font=dict(size=11, color="#a1a1aa"),
        ),
    )
    return fig


def filter_dataframe(df, access, providers, efforts, search_text, max_cost, max_time, brush_ranges):
    """Apply all toolbar filters + Parallel Coordinates brushed axis constraints."""
    dff = df.copy()
    if access != "All":
        dff = dff[dff["access_type"] == access]
    if providers:
        dff = dff[dff["provider"].isin(providers)]
    if efforts:
        dff = dff[dff["effort"].isin(efforts)]
    if search_text and search_text.strip():
        q = search_text.strip().lower()
        dff = dff[
            dff["model_name"].str.lower().str.contains(q, regex=False)
            | dff["provider"].str.lower().str.contains(q, regex=False)
        ]
    dff = dff[
        (dff["cost_per_task"].isna() | (dff["cost_per_task"] <= max_cost))
        & (dff["time_per_task_min"].isna() | (dff["time_per_task_min"] <= max_time))
    ]

    if brush_ranges:
        for col, ranges in brush_ranges.items():
            if not ranges or col not in dff.columns:
                continue
            if isinstance(ranges[0], (int, float)):
                low, high = min(ranges[0], ranges[1]), max(ranges[0], ranges[1])
                dff = dff[(dff[col] >= low) & (dff[col] <= high)]
            else:
                mask = pd.Series(False, index=dff.index)
                for r in ranges:
                    low, high = min(r[0], r[1]), max(r[0], r[1])
                    mask |= (dff[col] >= low) & (dff[col] <= high)
                dff = dff[mask]

    return dff.reset_index(drop=True)


def fmt_money(x):
    if pd.isna(x):
        return "—"
    return f"${x:.2f}" if x >= 0.1 else f"${x:.3f}"


weights_text = ", ".join(
    f"{c['label']} ×{c['weight']:g}" for c in META["categories"] if c["weight"] != 1
)

methodology_modal = dbc.Modal(
    [
        dbc.ModalHeader(dbc.ModalTitle("Methodology & Data Pipeline", style={"fontSize": "1rem", "fontWeight": 600})),
        dbc.ModalBody(
            [
                html.Div("1. Data Source", className="control-label mb-1"),
                html.P(
                    [
                        f"LiveBench (livebench.ai), release {RELEASE_DATE}: contamination-limited, regularly "
                        f"refreshed benchmarks across {len(CATEGORIES)} categories "
                        f"({', '.join(CAT_LABELS.values())}), plus the cost and LLM-call time LiveBench measured "
                        "while running each model. Model names, organizations and open-weight status come from "
                        "the LiveBench site. ",
                        html.Code("python data_prep.py"),
                        " re-fetches the newest release.",
                    ],
                    className="small text-secondary mb-3",
                ),
                html.Div("2. Metrics (computed as on livebench.ai)", className="control-label mb-1"),
                html.Ul(
                    [
                        html.Li(
                            "Overall score: weighted mean of the category scores"
                            + (f" ({weights_text}, the rest ×1)." if weights_text else ".")
                        ),
                        html.Li("Cost per task: total $ LiveBench spent on the model across all categories ÷ total questions."),
                        html.Li("Cost per successful task: cost per task ÷ overall score × 100 (penalizes failures and partial credit)."),
                        html.Li("Time per task: mean minutes spent in LLM calls per task over the agentic categories (Design, Research, Browser, Coding, Long Agentic); tool and sandbox time excluded."),
                        html.Li("Blended list price: (3 × input + 1 × output) $ per 1M tokens."),
                        html.Li("Workload simulator: a workload's cost per task prices each category at what the model spent per task in that category (category $ ÷ its questions), weighted by the workload mix."),
                        html.Li("Pareto frontiers are recomputed for any active filter subset and X/Y metric pair."),
                    ],
                    className="small text-secondary mb-3",
                ),
                html.Div("3. Core Analytical Questions", className="control-label mb-1"),
                html.P(
                    "Every model on the current leaderboard is a reasoning model, so the trade-off is no longer "
                    "'thinking vs. not thinking' but how much test-time compute (cost, time, tokens) each model "
                    "spends for its accuracy, and how close open-weight models are to closed APIs.",
                    className="small text-secondary mb-0",
                ),
            ]
        ),
        dbc.ModalFooter(
            dbc.Button("Close", id="close-modal", className="btn-ghost", size="sm")
        ),
    ],
    id="methodology-modal",
    is_open=False,
    size="lg",
    centered=True,
)


x_metric_options = [
    {"label": "X: Cost per Task ($)", "value": "cost_per_task"},
    {"label": "X: Cost per Success ($)", "value": "cost_per_success"},
    {"label": "X: Time per Task (min)", "value": "time_per_task_min"},
    {"label": "X: List Price ($/1M)", "value": "blended_price_1m"},
    {"label": "X: Output Tokens / Task", "value": "avg_output_tokens"},
]
y_metric_options = [{"label": "Y: Overall Score", "value": "global_score"}] + [
    {"label": f"Y: {label}", "value": key} for key, label in CATEGORIES
]

app.layout = html.Div(
    [
        dcc.Location(id="url", refresh=False),
        dcc.Download(id="download-csv"),
        dcc.Store(id="parcoords-brush-store", data={}),
        dcc.Store(id="active-preset-store", data="all"),
        methodology_modal,

        # Sticky Editorial Topbar
        html.Header(
            dbc.Container(
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                html.Div(
                                    [
                                        html.Span(className="brand-dot"),
                                        html.H1("LLM Reasoning & Test-Time Compute", className="brand-title"),
                                    ],
                                    className="brand-mark",
                                ),
                                html.P(
                                    f"LiveBench {RELEASE_DATE} · accuracy vs. cost, inference time and thinking tokens",
                                    className="brand-subtitle",
                                ),
                            ],
                            lg=6, md=6,
                        ),
                        dbc.Col(
                            html.Div(
                                [
                                    html.Div(
                                        dcc.Dropdown(
                                            id="release-select",
                                            options=[
                                                {"label": f"Release {data_prep.release_label(r)}", "value": r}
                                                for r in CACHED_RELEASES
                                            ],
                                            value=DEFAULT_RELEASE,
                                            clearable=False,
                                        ),
                                        style={"width": "165px"},
                                        className="me-2",
                                    ),
                                    html.Span(id="topbar-count-pill", className="status-pill me-2"),
                                    dbc.Button("Methodology", id="open-modal", className="btn-ghost me-2"),
                                    dbc.Button("Reset Filters", id="reset-btn", className="btn-ghost"),
                                ],
                                className="d-flex align-items-center justify-content-md-end flex-wrap gap-1 mt-2 mt-md-0",
                            ),
                            lg=6, md=6,
                            className="align-self-center",
                        ),
                    ],
                    className="align-items-center",
                ),
                fluid=True,
                style={"maxWidth": "1440px"},
            ),
            className="app-topbar",
        ),

        # Main Workspace Container
        dbc.Container(
            [
                # Quick Scenario Presets
                html.Div(
                    [
                        html.Span("Presets", className="preset-label"),
                        dbc.Button("All Models", id="preset-all", className="btn-preset btn-preset-active"),
                        dbc.Button("Closed APIs", id="preset-closed", className="btn-preset"),
                        dbc.Button("Open Weights", id="preset-open", className="btn-preset"),
                        dbc.Button(fast_label(_DEFAULT_CTRL), id="preset-fast", className="btn-preset",
                                   disabled=not _DEFAULT_CTRL["has_time"]),
                        dbc.Button(budget_label(_DEFAULT_CTRL), id="preset-budget", className="btn-preset",
                                   disabled=not _DEFAULT_CTRL["has_cost"]),
                        html.Span(id="active-brush-indicator", className="ms-auto"),
                    ],
                    className="preset-bar mt-3 mb-2",
                ),
                html.Div(release_notice(_DEFAULT_CTRL), id="release-notice"),

                # Compact Filter Toolbar
                html.Div(
                    dbc.Row(
                        [
                            dbc.Col(
                                [
                                    html.Label("Search", className="control-label"),
                                    dbc.Input(
                                        id="search-input",
                                        type="text",
                                        placeholder="Model or provider...",
                                        className="editorial-input",
                                        debounce=True,
                                    ),
                                ],
                                lg=2, md=4, sm=6, className="mb-2 mb-lg-0",
                            ),
                            dbc.Col(
                                [
                                    html.Label("Access", className="control-label"),
                                    dbc.RadioItems(
                                        id="access-filter",
                                        options=[
                                            {"label": "All", "value": "All"},
                                            {"label": "Open", "value": "Open Weights"},
                                            {"label": "Closed", "value": "Closed API"},
                                        ],
                                        value="All",
                                        className="segmented-control",
                                    ),
                                ],
                                lg=2, md=4, sm=6, className="mb-2 mb-lg-0",
                            ),
                            dbc.Col(
                                [
                                    html.Label("Providers", className="control-label"),
                                    dcc.Dropdown(
                                        id="provider-filter",
                                        options=[{"label": p, "value": p} for p in ALL_PROVIDERS],
                                        value=[],
                                        multi=True,
                                        placeholder="All providers",
                                    ),
                                ],
                                lg=2, md=4, sm=6, className="mb-2 mb-lg-0",
                            ),
                            dbc.Col(
                                [
                                    html.Label("Effort", className="control-label"),
                                    dcc.Dropdown(
                                        id="effort-filter",
                                        options=[{"label": e, "value": e} for e in ALL_EFFORTS],
                                        value=[],
                                        multi=True,
                                        placeholder="All efforts",
                                    ),
                                ],
                                lg=2, md=4, sm=6, className="mb-2 mb-lg-0",
                            ),
                            dbc.Col(
                                [
                                    html.Div(
                                        [
                                            html.Span("Max Cost / Task", className="control-label mb-0"),
                                            html.Span(id="cost-slider-label", className="mono small", style={"color": "#f4f4f5", "fontSize": "0.75rem"}),
                                        ],
                                        className="d-flex justify-content-between align-items-center mb-1",
                                    ),
                                    dcc.Slider(
                                        id="cost-slider",
                                        min=0.1,
                                        max=MAX_COST_CEIL,
                                        step=0.05,
                                        value=MAX_COST_CEIL,
                                        marks=cost_marks(MAX_COST_CEIL),
                                        disabled=not _DEFAULT_CTRL["has_cost"],
                                    ),
                                ],
                                lg=2, md=4, sm=6, className="mb-2 mb-lg-0",
                            ),
                            dbc.Col(
                                [
                                    html.Div(
                                        [
                                            html.Span("Max Time / Task", className="control-label mb-0"),
                                            html.Span(id="time-slider-label", className="mono small", style={"color": "#f4f4f5", "fontSize": "0.75rem"}),
                                        ],
                                        className="d-flex justify-content-between align-items-center mb-1",
                                    ),
                                    dcc.Slider(
                                        id="time-slider",
                                        min=5,
                                        max=MAX_TIME_CEIL,
                                        step=1,
                                        value=MAX_TIME_CEIL,
                                        marks=time_marks(MAX_TIME_CEIL),
                                        disabled=not _DEFAULT_CTRL["has_time"],
                                    ),
                                ],
                                lg=2, md=4, sm=6,
                            ),
                        ],
                        className="g-3 align-items-start",
                    ),
                    className="filter-panel mb-3",
                ),

                # Editorial KPI Strip
                dbc.Row(id="kpi-row", className="g-3 mb-3"),

                # Focused Tabbed Analytical Workspace
                dbc.Tabs(
                    [
                        # TAB 1: Frontier & Head-to-Head
                        dbc.Tab(
                            label="Frontier & Head-to-Head",
                            tab_id="tab-frontier",
                            children=[
                                html.Div(id="insight-frontier", className="insight-banner"),
                                dbc.Row(
                                [
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.H2("Efficiency Frontier", className="panel-title"),
                                                                html.P(
                                                                    "Bubble size = output tokens per task. Click any point to add or remove it from the Head-to-Head Inspector.",
                                                                    className="panel-subtitle",
                                                                ),
                                                            ]
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Div(
                                                                    dcc.Dropdown(
                                                                        id="scatter-x-metric",
                                                                        options=x_metric_options,
                                                                        value="cost_per_task",
                                                                        clearable=False,
                                                                    ),
                                                                    style={"width": "205px"},
                                                                ),
                                                                html.Div(
                                                                    dcc.Dropdown(
                                                                        id="scatter-y-metric",
                                                                        options=y_metric_options,
                                                                        value="global_score",
                                                                        clearable=False,
                                                                    ),
                                                                    style={"width": "180px"},
                                                                ),
                                                                dbc.Checklist(
                                                                    id="scatter-options",
                                                                    options=[
                                                                        {"label": "Log X", "value": "log"},
                                                                        {"label": "Pareto", "value": "pareto"},
                                                                    ],
                                                                    value=["log", "pareto"],
                                                                    inline=True,
                                                                    switch=True,
                                                                    className="small text-secondary ms-1 mt-1",
                                                                ),
                                                            ],
                                                            className="d-flex align-items-center flex-wrap gap-2",
                                                        ),
                                                    ],
                                                    className="panel-header",
                                                ),
                                                dcc.Graph(
                                                    id="scatter-graph",
                                                    config={"displayModeBar": True, "displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d"]},
                                                ),
                                            ],
                                            className="surface-card h-100",
                                        ),
                                        lg=8, className="mb-3 mb-lg-0",
                                    ),
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.H2("Head-to-Head Skill Inspector", className="panel-title"),
                                                        html.P(
                                                            f"Compare up to 4 models across all {len(CATEGORIES)} LiveBench categories.",
                                                            className="panel-subtitle",
                                                        ),
                                                    ],
                                                    className="mb-2",
                                                ),
                                                dcc.Dropdown(
                                                    id="radar-model-select",
                                                    options=[{"label": m, "value": m} for m in ALL_MODEL_NAMES],
                                                    value=DEFAULT_RADAR_MODELS,
                                                    multi=True,
                                                    placeholder="Select 1-4 models...",
                                                    className="mb-2",
                                                ),
                                                dcc.Graph(
                                                    id="radar-graph",
                                                    config={"displayModeBar": False},
                                                ),
                                                html.Div(id="radar-compare-strip", className="mt-2"),
                                            ],
                                            className="surface-card h-100",
                                        ),
                                        lg=4,
                                    ),
                                ],
                                className="g-3",
                            ),
                            ],
                        ),

                        # TAB 2: Open vs Closed Gap & Cost Breakdown
                        dbc.Tab(
                            label="Open vs Closed & Cost Breakdown",
                            tab_id="tab-gap",
                            children=[
                                html.Div(id="insight-gap", className="insight-banner"),
                                dbc.Row(
                                [
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.H2("Where Do Open Weights Trail?", className="panel-title"),
                                                                html.P(
                                                                    "Mean score of Closed API vs. Open Weights models by task category.",
                                                                    className="panel-subtitle",
                                                                ),
                                                            ]
                                                        ),
                                                        html.Div(
                                                            dbc.RadioItems(
                                                                id="gap-chart-mode",
                                                                options=[
                                                                    {"label": "Dumbbell", "value": "dumbbell"},
                                                                    {"label": "Violin", "value": "violin"},
                                                                ],
                                                                value="dumbbell",
                                                                className="segmented-control",
                                                            ),
                                                            style={"width": "170px"},
                                                        ),
                                                    ],
                                                    className="panel-header",
                                                ),
                                                dcc.Graph(
                                                    id="gap-graph",
                                                    config={"displayModeBar": False},
                                                ),
                                            ],
                                            className="surface-card h-100",
                                        ),
                                        lg=6, className="mb-3 mb-lg-0",
                                    ),
                                    dbc.Col(
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.H2("Where the Money Goes", className="panel-title"),
                                                                html.P(
                                                                    "Measured cost per task, split by the category it was spent on (12 most expensive in view).",
                                                                    className="panel-subtitle",
                                                                ),
                                                            ]
                                                        ),
                                                    ],
                                                    className="panel-header",
                                                ),
                                                dcc.Graph(
                                                    id="cost-graph",
                                                    config={"displayModeBar": False},
                                                ),
                                            ],
                                            className="surface-card h-100",
                                        ),
                                        lg=6,
                                    ),
                                ],
                                className="g-3",
                            ),
                            ],
                        ),

                        # TAB 3: Price Illusion, Lab Showdown & Release Trends
                        dbc.Tab(
                            label="Price Illusion & Lab Showdown",
                            tab_id="tab-illusion",
                            children=[
                                html.Div(id="insight-illusion", className="insight-banner"),
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            html.Div(
                                                [
                                                    html.Div(
                                                        [
                                                            html.Div(
                                                                [
                                                                    html.H2("The List Price Illusion", className="panel-title"),
                                                                    html.P(
                                                                        "Why cheap per-token list prices can still cost more per task when models think longer.",
                                                                        className="panel-subtitle",
                                                                    ),
                                                                ]
                                                            ),
                                                            html.Div(
                                                                dbc.RadioItems(
                                                                    id="illusion-chart-mode",
                                                                    options=[
                                                                        {"label": "List vs Actual", "value": "scatter"},
                                                                        {"label": "Token Eff.", "value": "efficiency"},
                                                                    ],
                                                                    value="scatter",
                                                                    className="segmented-control",
                                                                ),
                                                                style={"width": "195px"},
                                                            ),
                                                        ],
                                                        className="panel-header",
                                                    ),
                                                    dcc.Graph(
                                                        id="illusion-graph",
                                                        config={"displayModeBar": False},
                                                    ),
                                                ],
                                                className="surface-card h-100",
                                            ),
                                            lg=6, className="mb-3 mb-lg-0",
                                        ),
                                        dbc.Col(
                                            html.Div(
                                                [
                                                    html.Div(
                                                        [
                                                            html.Div(
                                                                [
                                                                    html.H2("Provider / Lab Showdown", className="panel-title"),
                                                                    html.P(
                                                                        "Best model score per lab across every LiveBench category (sorted by top overall score).",
                                                                        className="panel-subtitle",
                                                                    ),
                                                                ]
                                                            ),
                                                        ],
                                                        className="panel-header",
                                                    ),
                                                    dcc.Graph(
                                                        id="lab-graph",
                                                        config={"displayModeBar": False},
                                                    ),
                                                ],
                                                className="surface-card h-100",
                                            ),
                                            lg=6,
                                        ),
                                    ],
                                    className="g-3 mb-3",
                                ),
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.H2("Multi-Release Progress Over Time", className="panel-title"),
                                                        html.P(
                                                            "Tracks the top overall score of Closed API and Open Weights models across cached LiveBench releases.",
                                                            className="panel-subtitle",
                                                        ),
                                                    ]
                                                ),
                                            ],
                                            className="panel-header",
                                        ),
                                        dcc.Graph(
                                            id="trend-graph",
                                            config={"displayModeBar": False},
                                        ),
                                    ],
                                    className="surface-card",
                                ),
                            ],
                        ),

                        # TAB 4: Workload Simulator & Multi-Axis Brush
                        dbc.Tab(
                            label="Workload Simulator & Multi-Axis Brush",
                            tab_id="tab-simulator",
                            children=[
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.H2("Workload Recommendation Simulator", className="panel-title"),
                                                        html.P(
                                                            "Set your workload profile, volume, and optional budget/SLA guardrails to compare top single models vs. a Best-of-Breed Hybrid Router.",
                                                            className="panel-subtitle",
                                                        ),
                                                    ]
                                                ),
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            [
                                                                html.Label("Profile", className="control-label"),
                                                                dcc.Dropdown(
                                                                    id="workload-profile",
                                                                    options=[
                                                                        {"label": v["label"], "value": k}
                                                                        for k, v in WORKLOAD_PROFILES.items()
                                                                    ],
                                                                    value="coding",
                                                                    clearable=False,
                                                                ),
                                                            ],
                                                            style={"width": "215px"},
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Div(
                                                                    [
                                                                        html.Span("Volume: ", className="control-label mb-0 d-inline"),
                                                                        html.Span(id="volume-label", className="mono small text-light"),
                                                                    ],
                                                                    className="mb-1",
                                                                ),
                                                                dcc.Slider(
                                                                    id="volume-slider",
                                                                    min=100,
                                                                    max=10000,
                                                                    step=100,
                                                                    value=1000,
                                                                    marks={100: "100", 2500: "2.5k", 5000: "5k", 10000: "10k"},
                                                                ),
                                                            ],
                                                            style={"width": "210px"},
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Label("Max $/Mo", className="control-label"),
                                                                dbc.Input(
                                                                    id="sim-max-budget",
                                                                    type="number",
                                                                    min=0,
                                                                    step=100,
                                                                    placeholder="No cap",
                                                                    className="editorial-input guardrail-input",
                                                                    debounce=True,
                                                                ),
                                                            ]
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Label("Max Min/Task", className="control-label"),
                                                                dbc.Input(
                                                                    id="sim-max-time",
                                                                    type="number",
                                                                    min=1,
                                                                    step=5,
                                                                    placeholder="No cap",
                                                                    className="editorial-input guardrail-input",
                                                                    debounce=True,
                                                                ),
                                                            ]
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Label("Router Goal", className="control-label"),
                                                                dbc.RadioItems(
                                                                    id="router-mode",
                                                                    options=[
                                                                        {"label": "Accuracy", "value": "accuracy"},
                                                                        {"label": "Value", "value": "value"},
                                                                    ],
                                                                    value="accuracy",
                                                                    className="segmented-control",
                                                                ),
                                                            ],
                                                            style={"width": "155px"},
                                                        ),
                                                    ],
                                                    className="d-flex align-items-end flex-wrap gap-3",
                                                ),
                                            ],
                                            className="panel-header",
                                        ),
                                        dbc.Row(id="simulator-results-row", className="g-2"),
                                        html.Div(id="simulator-router-box"),
                                    ],
                                    className="surface-card mb-3",
                                ),
                                html.Div(
                                    [
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        html.H2("Multi-Axis Trade-Off Brush (Parallel Coordinates)", className="panel-title"),
                                                        html.P(
                                                            "Drag vertically along any axis to brush-select a range — cross-filters every chart and the table below.",
                                                            className="panel-subtitle",
                                                        ),
                                                    ]
                                                ),
                                                html.Div(
                                                    [
                                                        html.Span(id="brush-status-badge", className="me-2"),
                                                        dbc.Button("Clear Brush", id="clear-brush-btn", className="btn-ghost", size="sm"),
                                                    ],
                                                    className="d-flex align-items-center",
                                                ),
                                            ],
                                            className="panel-header",
                                        ),
                                        dcc.Graph(
                                            id="parcoords-graph",
                                            config={"displayModeBar": True, "displaylogo": False},
                                        ),
                                    ],
                                    className="surface-card",
                                ),
                            ],
                        ),
                    ],
                    id="workspace-tabs",
                    active_tab="tab-frontier",
                ),

                # Always-Accessible Synchronized Leaderboard
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    [
                                        html.H2("Model Benchmark Leaderboard", className="panel-title"),
                                        html.P(
                                            "Click any row to add/remove that model in the Head-to-Head Inspector. ★ marks Pareto-optimal models (Cost or Time).",
                                            className="panel-subtitle",
                                        ),
                                    ]
                                ),
                                html.Div(
                                    [
                                        html.Span(className="access-dot-closed me-1"),
                                        html.Span("Closed API", className="small text-secondary me-3"),
                                        html.Span(className="access-dot-open me-1"),
                                        html.Span("Open Weights", className="small text-secondary me-3"),
                                        dbc.Button("Export CSV", id="export-csv-btn", className="btn-ghost"),
                                    ],
                                    className="d-inline-flex align-items-center flex-wrap gap-1",
                                ),
                            ],
                            className="panel-header",
                        ),
                        dash_table.DataTable(
                            id="models-table",
                            columns=[
                                {"name": "#", "id": "rank", "type": "numeric"},
                                {"name": "Model", "id": "model_name"},
                                {"name": "Provider", "id": "provider"},
                                {"name": "Access", "id": "access_type"},
                                {"name": "Effort", "id": "effort"},
                                {"name": "Overall", "id": "global_score", "type": "numeric"},
                                {"name": "Agentic", "id": "long_agentic", "type": "numeric"},
                                {"name": "Coding", "id": "coding", "type": "numeric"},
                                {"name": "Reasoning", "id": "reasoning", "type": "numeric"},
                                {"name": "$ / Task", "id": "cost_per_task", "type": "numeric"},
                                {"name": "$ / Success", "id": "cost_per_success", "type": "numeric"},
                                {"name": "Min / Task", "id": "time_per_task_min", "type": "numeric"},
                                {"name": "$/1M List", "id": "blended_price_1m", "type": "numeric"},
                                {"name": "Frontier", "id": "frontier_badge"},
                            ],
                            page_size=15,
                            sort_action="native",
                            style_table={"overflowX": "auto"},
                            style_header={
                                "backgroundColor": "#18181c",
                                "color": "#a1a1aa",
                                "fontWeight": "600",
                                "fontSize": "11px",
                                "textTransform": "uppercase",
                                "letterSpacing": "0.05em",
                                "borderTop": "1px solid #222228",
                                "borderBottom": "1px solid #2e2e36",
                                "borderLeft": "none",
                                "borderRight": "none",
                                "padding": "9px 10px",
                            },
                            style_cell={
                                "backgroundColor": "#111114",
                                "color": "#e4e4e7",
                                "borderBottom": "1px solid #1c1c22",
                                "borderTop": "none",
                                "borderLeft": "none",
                                "borderRight": "none",
                                "padding": "8px 10px",
                                "fontSize": "12px",
                                "textAlign": "left",
                                "fontFamily": "Inter, sans-serif",
                                "cursor": "pointer",
                            },
                            style_cell_conditional=[
                                {
                                    "if": {"column_id": col},
                                    "fontFamily": "JetBrains Mono, monospace",
                                    "textAlign": "right",
                                }
                                for col in [
                                    "rank", "global_score", "long_agentic", "coding", "reasoning", "cost_per_task",
                                    "cost_per_success", "time_per_task_min", "blended_price_1m",
                                ]
                            ] + [
                                {"if": {"column_id": "model_name"}, "fontWeight": "600", "color": "#f4f4f5"},
                                {"if": {"column_id": "frontier_badge"}, "textAlign": "center", "color": "#10b981"},
                            ],
                            style_data_conditional=[
                                {
                                    "if": {"filter_query": '{access_type} = "Closed API"', "column_id": "model_name"},
                                    "borderLeft": f"3px solid {ACCESS_COLORS['Closed API']}",
                                },
                                {
                                    "if": {"filter_query": '{access_type} = "Open Weights"', "column_id": "model_name"},
                                    "borderLeft": f"3px solid {ACCESS_COLORS['Open Weights']}",
                                },
                                {
                                    "if": {"state": "active"},
                                    "backgroundColor": "#1f1f25",
                                    "border": "none",
                                },
                            ],
                        ),
                    ],
                    className="surface-card mt-3",
                ),

                # Footer
                html.Footer(
                    dbc.Row(
                        [
                            dbc.Col(
                                f"Source: LiveBench (livebench.ai), release {RELEASE_DATE}"
                                + (f" · fetched {META['fetched_at'][:10]}" if META.get("fetched_at") else ""),
                                md=8,
                            ),
                            dbc.Col("Built with Plotly & Dash", md=4, className="text-md-end"),
                        ]
                    ),
                    className="app-footer",
                ),
            ],
            fluid=True,
            style={"maxWidth": "1440px"},
        ),
    ]
)


# ==========================================================================
# Callbacks
# ==========================================================================

FILTER_INPUTS = [
    Input("release-select", "value"),
    Input("access-filter", "value"),
    Input("provider-filter", "value"),
    Input("effort-filter", "value"),
    Input("search-input", "value"),
    Input("cost-slider", "value"),
    Input("time-slider", "value"),
]


@app.callback(
    [
        Output("release-select", "value"),
        Output("access-filter", "value"),
        Output("effort-filter", "value"),
        Output("search-input", "value"),
        Output("workspace-tabs", "active_tab"),
        Output("radar-model-select", "value"),
    ],
    Input("url", "pathname"),
    State("url", "search"),
)
def hydrate_from_url(_, search):
    """Hydrate filters, active tab, and compared models from shareable URL query params."""
    if not search or search == "?":
        return (no_update,) * 6
    params = parse_qs(search.lstrip("?"))

    rel = params.get("release", [None])[0]
    rel_out = rel if rel in RELEASE_CACHE else no_update
    ctrl = get_release_controls(rel)

    acc = params.get("access", [None])[0]
    acc_out = acc if acc in ("All", "Open Weights", "Closed API") else no_update

    eff_raw = params.get("effort", [None])[0]
    eff_out = [e for e in eff_raw.split(",") if e in ctrl["efforts"]] if eff_raw else no_update

    q = params.get("q", [None])[0]
    q_out = q if q is not None else no_update

    tab = params.get("tab", [None])[0]
    tab_out = tab if tab in ("tab-frontier", "tab-gap", "tab-illusion", "tab-simulator") else no_update

    models_raw = params.get("models", [None])[0]
    models_out = [m for m in models_raw.split("|") if m in ctrl["model_names"]][:4] if models_raw else no_update

    return rel_out, acc_out, eff_out, q_out, tab_out, models_out


@app.callback(
    Output("url", "search"),
    [
        Input("release-select", "value"),
        Input("access-filter", "value"),
        Input("effort-filter", "value"),
        Input("search-input", "value"),
        Input("workspace-tabs", "active_tab"),
        Input("radar-model-select", "value"),
    ],
    prevent_initial_call=True,
)
def sync_state_to_url(release_id, access, efforts, search_text, active_tab, radar_models):
    """Encode active dashboard state into a clean shareable URL query string."""
    params = {}
    if release_id and release_id != DEFAULT_RELEASE:
        params["release"] = release_id
    if access and access != "All":
        params["access"] = access
    if efforts:
        params["effort"] = ",".join(efforts)
    if search_text and search_text.strip():
        params["q"] = search_text.strip()
    if active_tab and active_tab != "tab-frontier":
        params["tab"] = active_tab
    if radar_models and list(radar_models) != list(get_release_controls(release_id)["radar_defaults"]):
        params["models"] = "|".join(radar_models[:4])
    return ("?" + urlencode(params)) if params else ""


@app.callback(
    Output("methodology-modal", "is_open"),
    [Input("open-modal", "n_clicks"), Input("close-modal", "n_clicks")],
    [State("methodology-modal", "is_open")],
)
def toggle_modal(open_clicks, close_clicks, is_open):
    if open_clicks or close_clicks:
        return not is_open
    return is_open


@app.callback(
    [
        Output("search-input", "value", allow_duplicate=True),
        Output("access-filter", "value", allow_duplicate=True),
        Output("provider-filter", "value"),
        Output("effort-filter", "value", allow_duplicate=True),
        Output("cost-slider", "value"),
        Output("time-slider", "value"),
        Output("parcoords-brush-store", "data", allow_duplicate=True),
        Output("active-preset-store", "data"),
    ],
    [
        Input("reset-btn", "n_clicks"),
        Input("preset-all", "n_clicks"),
        Input("preset-closed", "n_clicks"),
        Input("preset-open", "n_clicks"),
        Input("preset-fast", "n_clicks"),
        Input("preset-budget", "n_clicks"),
    ],
    State("release-select", "value"),
    prevent_initial_call=True,
)
def apply_preset_or_reset(*args):
    trigger = ctx.triggered_id
    ctrl = get_release_controls(args[-1])
    max_cost, max_time = ctrl["max_cost"], ctrl["max_time"]
    if trigger == "preset-closed":
        return "", "Closed API", [], [], max_cost, max_time, {}, "closed"
    if trigger == "preset-open":
        return "", "Open Weights", [], [], max_cost, max_time, {}, "open"
    if trigger == "preset-fast":
        return "", "All", [], [], max_cost, ctrl["fast_time"], {}, "fast"
    if trigger == "preset-budget":
        return "", "All", [], [], ctrl["budget_cost"], max_time, {}, "budget"
    return "", "All", [], [], max_cost, max_time, {}, "all"


@app.callback(
    [
        Output("provider-filter", "options"),
        Output("provider-filter", "value", allow_duplicate=True),
        Output("effort-filter", "options"),
        Output("effort-filter", "value", allow_duplicate=True),
        Output("radar-model-select", "options"),
        Output("radar-model-select", "value", allow_duplicate=True),
        Output("cost-slider", "max"),
        Output("cost-slider", "marks"),
        Output("cost-slider", "value", allow_duplicate=True),
        Output("time-slider", "max"),
        Output("time-slider", "marks"),
        Output("time-slider", "value", allow_duplicate=True),
        Output("preset-fast", "children"),
        Output("preset-budget", "children"),
        Output("preset-fast", "disabled"),
        Output("preset-budget", "disabled"),
        Output("time-slider", "disabled"),
        Output("cost-slider", "disabled"),
        Output("release-notice", "children"),
    ],
    Input("release-select", "value"),
    [
        State("provider-filter", "value"),
        State("effort-filter", "value"),
        State("radar-model-select", "value"),
        State("cost-slider", "value"),
        State("cost-slider", "max"),
        State("time-slider", "value"),
        State("time-slider", "max"),
    ],
    prevent_initial_call=True,
)
def sync_controls_to_release(release_id, providers, efforts, radar_models, cost_val, cost_max, time_val, time_max):
    """Rebuild release-specific options and slider limits when the release changes.

    Selections that still exist in the new release are kept. A slider that was at
    its maximum ("no cap") stays at the new maximum; otherwise it is clamped.
    """
    ctrl = get_release_controls(release_id)

    providers_out = [p for p in (providers or []) if p in ctrl["providers"]]
    efforts_out = [e for e in (efforts or []) if e in ctrl["efforts"]]
    radar_out = [m for m in (radar_models or []) if m in ctrl["model_names"]][:4] or ctrl["radar_defaults"]

    def rescale(val, old_max, new_max):
        if val is None or old_max is None or val >= old_max:
            return new_max
        return min(val, new_max)

    return (
        [{"label": p, "value": p} for p in ctrl["providers"]],
        providers_out,
        [{"label": e, "value": e} for e in ctrl["efforts"]],
        efforts_out,
        [{"label": m, "value": m} for m in ctrl["model_names"]],
        radar_out,
        ctrl["max_cost"],
        cost_marks(ctrl["max_cost"]),
        rescale(cost_val, cost_max, ctrl["max_cost"]),
        ctrl["max_time"],
        time_marks(ctrl["max_time"]),
        rescale(time_val, time_max, ctrl["max_time"]),
        fast_label(ctrl),
        budget_label(ctrl),
        not ctrl["has_time"],
        not ctrl["has_cost"],
        not ctrl["has_time"],
        not ctrl["has_cost"],
        release_notice(ctrl),
    )


@app.callback(
    [
        Output("preset-all", "className"),
        Output("preset-closed", "className"),
        Output("preset-open", "className"),
        Output("preset-fast", "className"),
        Output("preset-budget", "className"),
    ],
    Input("active-preset-store", "data"),
)
def highlight_active_preset(active_preset):
    keys = ["all", "closed", "open", "fast", "budget"]
    return [
        "btn-preset btn-preset-active" if k == active_preset else "btn-preset"
        for k in keys
    ]


@app.callback(
    [Output("cost-slider-label", "children"), Output("time-slider-label", "children")],
    [Input("cost-slider", "value"), Input("time-slider", "value"), Input("release-select", "value")],
)
def update_slider_labels(max_cost, max_time, release_id):
    ctrl = get_release_controls(release_id)
    cost_txt = f"<= ${max_cost:g}" if ctrl["has_cost"] else "no data"
    time_txt = f"<= {max_time:g} min" if ctrl["has_time"] else "no data"
    return cost_txt, time_txt


@app.callback(
    Output("parcoords-brush-store", "data", allow_duplicate=True),
    Input("clear-brush-btn", "n_clicks"),
    prevent_initial_call=True,
)
def clear_parcoords_brush(_):
    return {}


@app.callback(
    Output("parcoords-brush-store", "data"),
    Input("parcoords-graph", "restyleData"),
    [State("parcoords-brush-store", "data"), State("release-select", "value")],
    prevent_initial_call=True,
)
def capture_parcoords_brush(restyle_data, current_store, release_id):
    if not restyle_data or not isinstance(restyle_data, list):
        return current_store or {}

    updated = dict(current_store or {})
    edits = restyle_data[0]
    if isinstance(edits, dict):
        for key, val in edits.items():
            if "constraintrange" in key:
                try:
                    dim_idx = int(key.split("[")[1].split("]")[0])
                    col_name = parcoords_axes(get_release_data(release_id)[0])[dim_idx][0]
                    constraint = val[0] if isinstance(val, list) and len(val) == 1 else val
                    if constraint is None:
                        updated.pop(col_name, None)
                    else:
                        updated[col_name] = constraint
                except (IndexError, ValueError):
                    continue
    return updated


@app.callback(
    [
        Output("parcoords-graph", "figure"),
        Output("brush-status-badge", "children"),
        Output("active-brush-indicator", "children"),
    ],
    FILTER_INPUTS + [Input("parcoords-brush-store", "data")],
)
def update_parcoords(release_id, access, providers, efforts, search_text, max_cost, max_time, brush_ranges):
    rel_models, _, _ = get_release_data(release_id)
    dff = filter_dataframe(rel_models, access, providers, efforts, search_text, max_cost, max_time, {})

    if dff.empty:
        fig = go.Figure()
        fig.add_annotation(text="No models match current filters.", showarrow=False, font=dict(size=14, color="#71717a"))
        return base_layout(fig, height=320), "", ""

    access_num = dff["access_type"].map({"Open Weights": 0, "Closed API": 1})
    dimensions = []
    for col, label in parcoords_axes(rel_models):
        dim = dict(
            label=label,
            values=dff[col],
            range=[float(rel_models[col].min()), float(rel_models[col].max())],
        )
        if brush_ranges and col in brush_ranges:
            dim["constraintrange"] = brush_ranges[col]
        dimensions.append(dim)

    fig = go.Figure(
        data=go.Parcoords(
            line=dict(
                color=access_num,
                colorscale=[[0.0, ACCESS_COLORS["Open Weights"]], [1.0, ACCESS_COLORS["Closed API"]]],
                showscale=True,
                cmin=0,
                cmax=1,
                colorbar=dict(
                    title="Access",
                    tickvals=[0, 1],
                    ticktext=["Open", "Closed"],
                    len=0.55,
                    thickness=10,
                    outlinewidth=0,
                ),
            ),
            dimensions=dimensions,
            labelangle=0,
            labelfont=dict(size=12, color="#e4e4e7", family="Inter, sans-serif"),
            tickfont=dict(size=10, color="#a1a1aa", family="JetBrains Mono, monospace"),
        )
    )
    fig = base_layout(fig, height=320)
    fig.update_layout(margin=dict(l=48, r=48, t=42, b=24))

    if brush_ranges:
        badge = html.Span(f"{len(brush_ranges)} axis brush(es) active", className="status-pill status-pill-active")
        top_indicator = html.Span(f"Axis Brush Active ({len(brush_ranges)})", className="status-pill status-pill-active")
    else:
        badge = html.Span("No active axis brush", className="status-pill")
        top_indicator = ""

    return fig, badge, top_indicator


def kpi_tile(label, value, meta, color_class):
    return dbc.Col(
        html.Div(
            [
                html.Div(label, className="kpi-label"),
                html.Div(value, className="kpi-value"),
                html.Div(meta, className="kpi-meta text-truncate" if isinstance(meta, str) else "kpi-meta"),
            ],
            className=f"kpi-tile {color_class}",
        ),
        lg=3, md=6,
    )


@app.callback(
    [
        Output("topbar-count-pill", "children"),
        Output("kpi-row", "children"),
        Output("insight-frontier", "children"),
        Output("insight-gap", "children"),
        Output("scatter-graph", "figure"),
        Output("gap-graph", "figure"),
        Output("cost-graph", "figure"),
        Output("models-table", "data"),
    ],
    FILTER_INPUTS + [
        Input("parcoords-brush-store", "data"),
        Input("scatter-x-metric", "value"),
        Input("scatter-y-metric", "value"),
        Input("scatter-options", "value"),
        Input("gap-chart-mode", "value"),
    ],
)
def update_linked_views(
    release_id, access, providers, efforts, search_text, max_cost, max_time,
    brush_ranges, x_metric, y_metric, scatter_options, gap_mode
):
    rel_models, rel_cats, _ = get_release_data(release_id)
    dff = filter_dataframe(rel_models, access, providers, efforts, search_text, max_cost, max_time, brush_ranges)

    c_df = dff[dff["access_type"] == "Closed API"]
    o_df = dff[dff["access_type"] == "Open Weights"]

    n_models = len(dff)
    topbar_text = f"{n_models} / {len(rel_models)} models"

    avg_c = c_df["global_score"].mean() if not c_df.empty else np.nan
    avg_o = o_df["global_score"].mean() if not o_df.empty else np.nan
    gap_pts = (avg_c - avg_o) if pd.notna(avg_c) and pd.notna(avg_o) else np.nan
    best_c = c_df["global_score"].max() if not c_df.empty else np.nan
    best_o = o_df["global_score"].max() if not o_df.empty else np.nan

    med_cost = dff["cost_per_task"].median() if not dff.empty else np.nan
    med_time = dff["time_per_task_min"].median() if not dff.empty else np.nan
    med_success = dff["cost_per_success"].median() if not dff.empty else np.nan

    top = dff.iloc[0] if not dff.empty else None

    kpis = [
        kpi_tile(
            "Models in Cohort",
            f"{n_models} / {len(df_models)}",
            [
                html.Span(f"{len(c_df)} Closed", style={"color": ACCESS_COLORS["Closed API"]}),
                html.Span("  ·  ", className="text-muted"),
                html.Span(f"{len(o_df)} Open", style={"color": ACCESS_COLORS["Open Weights"]}),
            ],
            "kpi-tile-sky",
        ),
        kpi_tile(
            "Closed vs Open Gap",
            f"{gap_pts:+.1f} pts" if pd.notna(gap_pts) else "—",
            f"Mean {avg_c:.1f} vs {avg_o:.1f}  ·  best {best_c:.1f} vs {best_o:.1f}"
            if pd.notna(gap_pts) else "Select both access types to compare",
            "kpi-tile-emerald",
        ),
        kpi_tile(
            "Median Test-Time Compute",
            f"{fmt_money(med_cost)} / task" if pd.notna(med_cost) else "—",
            f"{med_time:.0f} min per task  ·  {fmt_money(med_success)} per success"
            if pd.notna(med_time)
            else (f"no time data  ·  {fmt_money(med_success)} per success" if pd.notna(med_success) else "—"),
            "kpi-tile-rose",
        ),
        kpi_tile(
            "Top Ranked in View",
            f"{top['global_score']:.1f}" if top is not None else "—",
            f"{top['model_name']} ({fmt_money(top['cost_per_task'])}/task)" if top is not None else "—",
            "kpi-tile-amber",
        ),
    ]

    if dff.empty:
        empty_fig = base_layout(go.Figure(), height=430)
        empty_fig.add_annotation(text="No models match current filters.", showarrow=False, font=dict(size=14, color="#71717a"))
        empty_insight = [html.Span("INSIGHT", className="insight-tag"), html.Span("No models match the active filters — widen your sliders or reset filters.")]
        return topbar_text, kpis, empty_insight, empty_insight, empty_fig, empty_fig, empty_fig, []

    # ------------------------------------------------------------------
    # 1. Efficiency Frontier Scatter
    # ------------------------------------------------------------------
    x_labels = {
        "cost_per_task": "Measured Cost per Task ($)",
        "cost_per_success": "Cost per Successful Task ($)",
        "time_per_task_min": "Inference Time per Task (minutes in LLM calls)",
        "blended_price_1m": "Blended List Price ($ / 1M tokens, 3:1 in:out)",
        "avg_output_tokens": "Average Output Tokens per Task",
    }
    y_labels = {"global_score": "LiveBench Overall Score", **{k: f"{v} Score" for k, v in CATEGORIES}}
    opts = scatter_options or []
    use_log = "log" in opts
    show_pareto = "pareto" in opts

    plot_df = dff.dropna(subset=[x_metric, y_metric])
    scatter_fig = px.scatter(
        plot_df,
        x=x_metric,
        y=y_metric,
        color="access_type",
        size="avg_output_tokens",
        size_max=22,
        color_discrete_map=ACCESS_COLORS,
        log_x=use_log,
        custom_data=["model_name"],
        hover_name="model_name",
        hover_data={
            "provider": True,
            "global_score": ":.1f",
            "cost_per_task": ":$.3f",
            "time_per_task_min": ":.1f",
            "blended_price_1m": ":$.2f",
            "avg_output_tokens": ":,.0f",
            "access_type": False,
        },
        labels={
            x_metric: x_labels[x_metric],
            y_metric: y_labels[y_metric],
            "access_type": "Access",
            "global_score": "Overall",
            "cost_per_task": "$ / Task",
            "time_per_task_min": "Min / Task",
            "blended_price_1m": "List $/1M",
            "avg_output_tokens": "Output Tokens / Task",
        },
    )
    scatter_fig.update_traces(
        marker=dict(opacity=0.88, line=dict(width=1, color="#09090b")),
    )

    # Dynamic Pareto Frontier (every X metric is "lower is better")
    if show_pareto:
        pareto_mask = data_prep.compute_pareto_frontier(plot_df, x_metric, y_metric)
        pareto_df = plot_df[pareto_mask].sort_values(x_metric, ascending=True)

        if len(pareto_df) >= 2:
            scatter_fig.add_trace(
                go.Scatter(
                    x=pareto_df[x_metric],
                    y=pareto_df[y_metric],
                    mode="lines+markers+text",
                    name="Pareto Frontier",
                    line=dict(color="#10b981", width=1.8, dash="dot"),
                    marker=dict(size=7, color="#10b981", symbol="circle-open", line=dict(width=2)),
                    text=pareto_df["model_name"],
                    textposition="top center",
                    textfont=dict(size=10, color="#6ee7b7", family="Inter, sans-serif"),
                    hoverinfo="skip",
                )
            )

    if plot_df.empty:
        scatter_fig.add_annotation(
            text=f"No {x_labels[x_metric].split(' (')[0].lower()} data in this release for the models in view.",
            showarrow=False,
            font=dict(size=13, color="#a1a1aa"),
            xref="paper", yref="paper", x=0.5, y=0.5,
        )

    scatter_fig = base_layout(scatter_fig, height=460)
    scatter_fig.update_layout(
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="left",
            x=0,
            font=dict(size=11, color="#a1a1aa"),
            bgcolor="rgba(0,0,0,0)",
        ),
        margin=dict(l=52, r=20, t=42, b=46),
    )

    # ------------------------------------------------------------------
    # 2. Closed vs Open Gap by Category
    # ------------------------------------------------------------------
    dff_cats = rel_cats[rel_cats["model_name"].isin(dff["model_name"])]
    closed, open_ = "Closed API", "Open Weights"

    if gap_mode == "dumbbell":
        summary = (
            dff_cats.groupby(["category", "access_type"])["score"]
            .mean()
            .unstack("access_type")
            .reset_index()
        )
        both = closed in summary.columns and open_ in summary.columns
        if both:
            summary["gap"] = summary[closed] - summary[open_]
            summary = summary.sort_values("gap", ascending=True)

        gap_fig = go.Figure()
        if both:
            for _, row in summary.iterrows():
                gap_fig.add_trace(
                    go.Scatter(
                        x=[row[open_], row[closed]],
                        y=[row["category"], row["category"]],
                        mode="lines",
                        line=dict(color="#3f3f46", width=3),
                        showlegend=False,
                        hoverinfo="skip",
                    )
                )
                gap_fig.add_annotation(
                    x=(row[open_] + row[closed]) / 2,
                    y=row["category"],
                    text=f"{row['gap']:+.1f}",
                    showarrow=False,
                    yshift=14,
                    font=dict(size=11, color="#10b981", family="JetBrains Mono, monospace"),
                )
        for access_type, label in ((open_, "Open Weights Mean"), (closed, "Closed API Mean")):
            if access_type in summary.columns:
                gap_fig.add_trace(
                    go.Scatter(
                        x=summary[access_type],
                        y=summary["category"],
                        mode="markers",
                        name=label,
                        marker=dict(color=ACCESS_COLORS[access_type], size=12, line=dict(width=1.5, color="#09090b")),
                        hovertemplate=f"%{{y}}<br>{label}: <b>%{{x:.1f}}</b><extra></extra>",
                    )
                )
        gap_fig = base_layout(gap_fig, height=410)
        gap_fig.update_layout(
            xaxis_title="Mean LiveBench Category Score (0-100)",
            yaxis_title="",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            margin=dict(l=110, r=24, t=38, b=44),
        )
    else:
        gap_fig = px.violin(
            dff_cats,
            x="category",
            y="score",
            color="access_type",
            box=True,
            points="all",
            color_discrete_map=ACCESS_COLORS,
            hover_name="model_name",
            labels={"score": "Category Score", "category": "", "access_type": "Access"},
        )
        gap_fig = base_layout(gap_fig, height=410)
        gap_fig.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            margin=dict(l=48, r=20, t=38, b=64),
        )

    # ------------------------------------------------------------------
    # 3. Where the Money Goes (cost per task by category)
    # ------------------------------------------------------------------
    share_cols = [(k, f"cost_share_{k}") for k in CAT_KEYS if f"cost_share_{k}" in dff.columns]
    cost_df = (
        dff.dropna(subset=["cost_per_task"])
        .sort_values("cost_per_task", ascending=False)
        .head(12)
        .sort_values("cost_per_task", ascending=True)
    )
    cost_fig = go.Figure()
    for i, (key, col) in enumerate(share_cols):
        cost_fig.add_trace(
            go.Bar(
                y=cost_df["model_name"],
                x=cost_df[col],
                name=CAT_LABELS[key],
                orientation="h",
                marker=dict(color=CATEGORY_PALETTE[i % len(CATEGORY_PALETTE)], opacity=0.88),
                hovertemplate=f"<b>%{{y}}</b><br>{CAT_LABELS[key]}: $%{{x:.3f}} per task<extra></extra>",
            )
        )
    cost_fig.add_trace(
        go.Scatter(
            y=cost_df["model_name"],
            x=cost_df["cost_per_task"],
            mode="text",
            text=[fmt_money(v) for v in cost_df["cost_per_task"]],
            textposition="middle right",
            textfont=dict(size=10, color="#fda4af", family="JetBrains Mono, monospace"),
            showlegend=False,
            hoverinfo="skip",
        )
    )
    cost_fig = base_layout(cost_fig, height=410)
    cost_fig.update_layout(
        barmode="stack",
        xaxis_title="Measured Cost per Task ($)",
        xaxis_range=[0, float(cost_df["cost_per_task"].max()) * 1.18] if not cost_df.empty else None,
        yaxis_title="",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=10)),
        margin=dict(l=175, r=24, t=56, b=44),
    )

    # ------------------------------------------------------------------
    # 4. Leaderboard Table Data
    # ------------------------------------------------------------------
    table_df = dff.copy()
    table_df["frontier_badge"] = np.where(
        table_df["pareto_cost"] & table_df["pareto_speed"],
        "★ Cost & Time",
        np.where(
            table_df["pareto_cost"],
            "★ Cost",
            np.where(table_df["pareto_speed"], "★ Time", "—"),
        ),
    )
    for col in ["cost_per_task", "cost_per_success"]:
        table_df[col] = table_df[col].round(3)
    table_df["time_per_task_min"] = table_df["time_per_task_min"].round(1)
    table_data = table_df.to_dict("records")

    # ------------------------------------------------------------------
    # Dynamic 1-Line Insight Banners (Tab 1 & Tab 2)
    # ------------------------------------------------------------------
    frontier_parts = [
        html.Span("TAKEAWAY", className="insight-tag"),
        html.Span("Overall leader: "),
        html.Strong(f"{top['model_name']} ({top['global_score']:.1f}, {fmt_money(top['cost_per_task'])}/task)"),
    ]
    if not o_df.empty:
        top_o = o_df.iloc[0]
        frontier_parts.extend([
            html.Span(" · Top Open Weights: "),
            html.Strong(f"{top_o['model_name']} ({top_o['global_score']:.1f}, {fmt_money(top_o['cost_per_task'])}/task)"),
        ])
    cost_pareto = dff[dff["pareto_cost"]].dropna(subset=["cost_per_task"]).sort_values("cost_per_task")
    if not cost_pareto.empty:
        val_pick = cost_pareto.iloc[len(cost_pareto) // 2]
        frontier_parts.extend([
            html.Span(" · Cost-frontier sweet spot: "),
            html.Strong(f"{val_pick['model_name']} ({val_pick['global_score']:.1f} @ {fmt_money(val_pick['cost_per_task'])}/task)"),
        ])

    cat_summary = dff_cats.groupby(["category", "access_type"])["score"].mean().unstack("access_type")
    if closed in cat_summary.columns and open_ in cat_summary.columns:
        diffs = (cat_summary[closed] - cat_summary[open_]).dropna()
        narrow_cat, narrow_val = diffs.idxmin(), diffs.min()
        wide_cat, wide_val = diffs.idxmax(), diffs.max()
        c_med = c_df["cost_per_task"].median()
        o_med = o_df["cost_per_task"].median()
        ratio_txt = f" at {c_med / o_med:.1f}× lower median cost/task" if pd.notna(c_med) and pd.notna(o_med) and o_med > 0 else ""
        gap_insight = [
            html.Span("TAKEAWAY", className="insight-tag"),
            html.Span("Open Weights trail Closed APIs by "),
            html.Strong(f"{gap_pts:+.1f} pts"),
            html.Span(f" overall — narrowest in {narrow_cat} ({narrow_val:+.1f}), widest in {wide_cat} ({wide_val:+.1f}){ratio_txt}."),
        ]
    else:
        gap_insight = [
            html.Span("TAKEAWAY", className="insight-tag"),
            html.Span(f"Showing {len(dff)} models ({access} filter active) — switch Access to 'All' to compare Closed API vs. Open Weights category gaps."),
        ]

    return topbar_text, kpis, frontier_parts, gap_insight, scatter_fig, gap_fig, cost_fig, table_data


@app.callback(
    [
        Output("insight-illusion", "children"),
        Output("illusion-graph", "figure"),
        Output("lab-graph", "figure"),
        Output("trend-graph", "figure"),
    ],
    FILTER_INPUTS + [
        Input("parcoords-brush-store", "data"),
        Input("illusion-chart-mode", "value"),
    ],
)
def update_illusion_and_labs(
    release_id, access, providers, efforts, search_text, max_cost, max_time,
    brush_ranges, illusion_mode
):
    rel_models, _, rel_meta = get_release_data(release_id)
    dff = filter_dataframe(rel_models, access, providers, efforts, search_text, max_cost, max_time, brush_ranges)
    rel_cats_meta = [(c["key"], c["label"]) for c in rel_meta["categories"] if c["key"] in dff.columns]

    # ------------------------------------------------------------------
    # 1. Multi-Release Trend Figure (built across all cached releases)
    # ------------------------------------------------------------------
    trend_rows = []
    for rel in sorted(RELEASE_CACHE.keys()):
        rm, _, rmeta = RELEASE_CACHE[rel]
        c_sub = rm[rm["access_type"] == "Closed API"]
        o_sub = rm[rm["access_type"] == "Open Weights"]
        trend_rows.append({
            "release_date": rmeta["release_date"],
            "best_closed": c_sub["global_score"].max() if not c_sub.empty else np.nan,
            "best_open": o_sub["global_score"].max() if not o_sub.empty else np.nan,
            "median_cost": rm["cost_per_task"].median(),
            "n_models": len(rm),
        })
    trend_df = pd.DataFrame(trend_rows)
    trend_fig = go.Figure()
    if len(trend_df) >= 2:
        trend_fig.add_trace(
            go.Scatter(
                x=trend_df["release_date"], y=trend_df["best_closed"],
                mode="lines+markers+text", name="Top Closed API",
                line=dict(color=ACCESS_COLORS["Closed API"], width=2.4),
                text=[f"{v:.1f}" for v in trend_df["best_closed"]], textposition="top center",
                textfont=dict(size=10, color=ACCESS_COLORS["Closed API"], family="JetBrains Mono, monospace"),
            )
        )
        trend_fig.add_trace(
            go.Scatter(
                x=trend_df["release_date"], y=trend_df["best_open"],
                mode="lines+markers+text", name="Top Open Weights",
                line=dict(color=ACCESS_COLORS["Open Weights"], width=2.4),
                text=[f"{v:.1f}" for v in trend_df["best_open"]], textposition="bottom center",
                textfont=dict(size=10, color=ACCESS_COLORS["Open Weights"], family="JetBrains Mono, monospace"),
            )
        )
        trend_fig = base_layout(trend_fig, height=250)
        trend_fig.update_layout(
            yaxis_title="Top Overall Score",
            xaxis_title="LiveBench Release",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            margin=dict(l=48, r=24, t=34, b=40),
        )
    else:
        row0 = trend_df.iloc[0]
        trend_fig = base_layout(trend_fig, height=180)
        trend_fig.add_annotation(
            text=(
                f"1 cached release loaded ({row0['release_date']}: Top Closed {row0['best_closed']:.1f}, "
                f"Top Open {row0['best_open']:.1f}, Median {fmt_money(row0['median_cost'])}/task).<br>"
                "Run `python data_prep.py --history 3` to cache past releases and unlock multi-release trend lines."
            ),
            showarrow=False,
            font=dict(size=12, color="#a1a1aa"),
        )
        trend_fig.update_xaxes(visible=False)
        trend_fig.update_yaxes(visible=False)

    if dff.empty:
        empty_fig = base_layout(go.Figure(), height=410)
        empty_fig.add_annotation(text="No models match current filters.", showarrow=False, font=dict(size=14, color="#71717a"))
        empty_insight = [html.Span("TAKEAWAY", className="insight-tag"), html.Span("No models match the active filters.")]
        return empty_insight, empty_fig, empty_fig, trend_fig

    # ------------------------------------------------------------------
    # 2. The List Price Illusion (Scatter vs Token Efficiency)
    # ------------------------------------------------------------------
    ill_df = dff.dropna(subset=["blended_price_1m", "cost_per_task", "avg_output_tokens"]).copy()
    ill_df = ill_df[(ill_df["blended_price_1m"] > 0) & (ill_df["cost_per_task"] > 0) & (ill_df["avg_output_tokens"] > 0)]
    ill_df["score_per_10k_tok"] = (ill_df["global_score"] / (ill_df["avg_output_tokens"] / 10000.0)).round(2)
    ill_df["cost_to_list_ratio"] = ill_df["cost_per_task"] / ill_df["blended_price_1m"]

    if ill_df.empty:
        illusion_fig = base_layout(go.Figure(), height=420)
        illusion_fig.add_annotation(text="No pricing/token data available for this cohort.", showarrow=False, font=dict(size=13, color="#71717a"))
    elif illusion_mode == "scatter":
        illusion_fig = px.scatter(
            ill_df,
            x="blended_price_1m",
            y="cost_per_task",
            color="access_type",
            size="avg_output_tokens",
            size_max=24,
            log_x=True,
            log_y=True,
            color_discrete_map=ACCESS_COLORS,
            hover_name="model_name",
            hover_data={
                "provider": True,
                "global_score": ":.1f",
                "blended_price_1m": ":$.2f",
                "cost_per_task": ":$.3f",
                "avg_output_tokens": ":,.0f",
                "score_per_10k_tok": ":.1f",
                "access_type": False,
            },
            labels={
                "blended_price_1m": "Blended List Price ($ / 1M tokens)",
                "cost_per_task": "Actual Measured Cost per Task ($)",
                "avg_output_tokens": "Output Tokens / Task",
                "score_per_10k_tok": "Score / 10k Output Tok",
                "access_type": "Access",
            },
        )
        illusion_fig.update_traces(marker=dict(opacity=0.88, line=dict(width=1, color="#09090b")))

        # Median ratio reference line: above = verbose/expensive for its list price; below = concise
        med_ratio = float(ill_df["cost_to_list_ratio"].median())
        x_min, x_max = float(ill_df["blended_price_1m"].min()), float(ill_df["blended_price_1m"].max())
        illusion_fig.add_trace(
            go.Scatter(
                x=[x_min, x_max],
                y=[x_min * med_ratio, x_max * med_ratio],
                mode="lines",
                name="Median Verbosity Line",
                line=dict(color="#52525b", width=1.5, dash="dash"),
                hoverinfo="skip",
            )
        )
        # Annotate top 2 most verbose-for-list-price and top 2 most concise high-scoring models
        high_score = ill_df[ill_df["global_score"] >= ill_df["global_score"].median()]
        outliers = pd.concat([
            ill_df.nlargest(2, "cost_to_list_ratio"),
            high_score.nsmallest(2, "cost_to_list_ratio"),
        ]).drop_duplicates(subset=["model_name"])
        for _, r in outliers.iterrows():
            illusion_fig.add_annotation(
                x=np.log10(r["blended_price_1m"]),
                y=np.log10(r["cost_per_task"]),
                text=r["model_name"],
                showarrow=True,
                arrowhead=0,
                arrowcolor="#52525b",
                ax=0,
                ay=-22 if r["cost_to_list_ratio"] >= med_ratio else 22,
                font=dict(size=10, color="#e4e4e7", family="Inter, sans-serif"),
            )
        illusion_fig = base_layout(illusion_fig, height=420)
        illusion_fig.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, font=dict(size=11)),
            margin=dict(l=54, r=20, t=42, b=46),
        )
    else:
        eff_df = ill_df.nlargest(15, "score_per_10k_tok").sort_values("score_per_10k_tok", ascending=True)
        illusion_fig = px.bar(
            eff_df,
            x="score_per_10k_tok",
            y="model_name",
            color="access_type",
            orientation="h",
            color_discrete_map=ACCESS_COLORS,
            hover_data={
                "global_score": ":.1f",
                "avg_output_tokens": ":,.0f",
                "cost_per_task": ":$.3f",
                "access_type": False,
            },
            labels={
                "score_per_10k_tok": "Token Efficiency (Overall Score per 10k Output Tokens)",
                "model_name": "",
                "access_type": "Access",
            },
        )
        illusion_fig = base_layout(illusion_fig, height=420)
        illusion_fig.update_layout(
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(size=11)),
            margin=dict(l=165, r=24, t=40, b=44),
        )

    # ------------------------------------------------------------------
    # 3. Provider / Lab Showdown Heatmap
    # ------------------------------------------------------------------
    cat_keys_rel = [k for k, _ in rel_cats_meta]
    cat_short = [SHORT_LABELS.get(k, lbl) for k, lbl in rel_cats_meta]
    prov_order = (
        dff.groupby("provider")["global_score"]
        .max()
        .sort_values(ascending=False)
        .head(12)
        .index.tolist()
    )
    z_vals, text_vals, hover_vals = [], [], []
    for prov in prov_order[::-1]:
        p_sub = dff[dff["provider"] == prov]
        z_row, t_row, h_row = [], [], []
        for k, lbl in rel_cats_meta:
            valid = p_sub.dropna(subset=[k])
            if valid.empty:
                z_row.append(np.nan)
                t_row.append("—")
                h_row.append(f"<b>{prov}</b> · {lbl}: No data")
            else:
                best = valid.loc[valid[k].idxmax()]
                z_row.append(best[k])
                t_row.append(f"{best[k]:.1f}")
                h_row.append(f"<b>{prov}</b> · {lbl}<br>Best: <b>{best['model_name']}</b> ({best[k]:.1f})<br>Cost: {fmt_money(best['cost_per_task'])}/task")
        z_vals.append(z_row)
        text_vals.append(t_row)
        hover_vals.append(h_row)

    lab_fig = go.Figure(
        data=go.Heatmap(
            z=z_vals,
            x=cat_short,
            y=prov_order[::-1],
            text=text_vals,
            texttemplate="%{text}",
            textfont=dict(size=10, family="JetBrains Mono, monospace"),
            customdata=hover_vals,
            hovertemplate="%{customdata}<extra></extra>",
            colorscale=[[0.0, "#18181c"], [0.45, "#1e3a5f"], [0.75, "#0d9488"], [1.0, "#f59e0b"]],
            zmin=35,
            zmax=95,
            showscale=True,
            colorbar=dict(title="Best", thickness=10, len=0.7, outlinewidth=0),
        )
    )
    lab_fig = base_layout(lab_fig, height=420)
    lab_fig.update_layout(
        margin=dict(l=118, r=24, t=24, b=40),
        xaxis=dict(side="top", gridcolor="rgba(0,0,0,0)"),
        yaxis=dict(gridcolor="rgba(0,0,0,0)"),
    )

    # ------------------------------------------------------------------
    # Dynamic Insight Banner for Tab 3
    # ------------------------------------------------------------------
    if not ill_df.empty:
        most_verbose = ill_df.loc[ill_df["cost_to_list_ratio"].idxmax()]
        most_eff = ill_df.loc[ill_df["score_per_10k_tok"].idxmax()]
        top_lab = prov_order[0] if prov_order else "—"
        illusion_insight = [
            html.Span("TAKEAWAY", className="insight-tag"),
            html.Span("Biggest list-price illusion: "),
            html.Strong(f"{most_verbose['model_name']} (${most_verbose['blended_price_1m']:.2f}/1M list → {fmt_money(most_verbose['cost_per_task'])}/task, {most_verbose['avg_output_tokens']/1000:.0f}k tok)"),
            html.Span(" · Most token-efficient: "),
            html.Strong(f"{most_eff['model_name']} ({most_eff['score_per_10k_tok']:.1f} pts/10k tok)"),
            html.Span(f" · Leading lab: "),
            html.Strong(top_lab),
        ]
    else:
        illusion_insight = [html.Span("TAKEAWAY", className="insight-tag"), html.Span("Insufficient pricing data in current filter.")]

    return illusion_insight, illusion_fig, lab_fig, trend_fig


@app.callback(
    Output("download-csv", "data"),
    Input("export-csv-btn", "n_clicks"),
    [State(i.component_id, i.component_property) for i in FILTER_INPUTS] + [State("parcoords-brush-store", "data")],
    prevent_initial_call=True,
)
def export_filtered_csv(_, release_id, access, providers, efforts, search_text, max_cost, max_time, brush_ranges):
    rel_models, _, rel_meta = get_release_data(release_id)
    dff = filter_dataframe(rel_models, access, providers, efforts, search_text, max_cost, max_time, brush_ranges)
    filename = f"livebench_{rel_meta['release']}_filtered.csv"
    return dcc.send_data_frame(dff.to_csv, filename, index=False)


@app.callback(
    Output("radar-model-select", "value", allow_duplicate=True),
    [
        Input("scatter-graph", "clickData"),
        Input("models-table", "active_cell"),
    ],
    [
        State("radar-model-select", "value"),
        State("models-table", "derived_viewport_data"),
    ],
    prevent_initial_call=True,
)
def sync_selection_to_radar(click_data, active_cell, selected_models, viewport_data):
    trigger = ctx.triggered_id
    clicked_model = None

    if trigger == "scatter-graph" and click_data and "points" in click_data:
        custom = click_data["points"][0].get("customdata")
        if custom:
            clicked_model = custom[0]
    elif trigger == "models-table" and active_cell and viewport_data:
        row_idx = active_cell.get("row")
        if row_idx is not None and 0 <= row_idx < len(viewport_data):
            clicked_model = viewport_data[row_idx].get("model_name")

    if not clicked_model:
        return selected_models

    current = list(selected_models or [])
    if clicked_model in current:
        if len(current) > 1:
            current.remove(clicked_model)
    else:
        if len(current) >= 4:
            current.pop(0)
        current.append(clicked_model)
    return current


@app.callback(
    [Output("radar-graph", "figure"), Output("radar-compare-strip", "children")],
    [Input("radar-model-select", "value"), Input("release-select", "value")],
)
def update_radar(selected_models, release_id):
    rel_models, _, rel_meta = get_release_data(release_id)
    rel_cats_present = [c for c in rel_meta["categories"] if c["key"] in rel_models.columns]
    rel_cat_keys = [c["key"] for c in rel_cats_present]
    categories = [SHORT_LABELS.get(c["key"], c["label"]) for c in rel_cats_present]

    fig = go.Figure()
    if not selected_models:
        fig.add_annotation(
            text="Select 1–4 models above or click a scatter point / table row.",
            showarrow=False,
            font=dict(size=12, color="#71717a"),
        )
        return base_layout(fig, height=310), ""

    chips = []
    for i, model_name in enumerate(selected_models[:4]):
        row = rel_models[rel_models["model_name"] == model_name]
        if row.empty:
            continue
        r = row.iloc[0]
        vals = [r[c] for c in rel_cat_keys]
        vals_closed = vals + [vals[0]]
        cats_closed = categories + [categories[0]]
        color = RADAR_PALETTE[i % len(RADAR_PALETTE)]

        fig.add_trace(
            go.Scatterpolar(
                r=vals_closed,
                theta=cats_closed,
                fill="toself",
                fillcolor=f"rgba({int(color[1:3],16)}, {int(color[3:5],16)}, {int(color[5:7],16)}, 0.12)",
                line=dict(color=color, width=2),
                name=model_name,
                hovertemplate=f"<b>{model_name}</b><br>%{{theta}}: <b>%{{r:.1f}}</b><extra></extra>",
            )
        )

        time_txt = f"{r['time_per_task_min']:.0f} min" if pd.notna(r["time_per_task_min"]) else "— min"
        chips.append(
            dbc.Col(
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span(
                                    style={
                                        "display": "inline-block",
                                        "width": "7px",
                                        "height": "7px",
                                        "borderRadius": "50%",
                                        "backgroundColor": color,
                                        "marginRight": "6px",
                                    }
                                ),
                                html.Span(model_name, className="compare-chip-name"),
                            ],
                            className="d-flex align-items-center",
                        ),
                        html.Div(
                            f"{r['global_score']:.1f} pts · {time_txt} · {fmt_money(r['cost_per_task'])}/task",
                            className="compare-chip-metrics",
                        ),
                    ],
                    className="compare-chip",
                ),
                xs=6,
            )
        )

    fig = base_layout(fig, height=310)
    fig.update_layout(
        polar=dict(
            bgcolor="#0d0d10",
            radialaxis=dict(
                visible=True,
                range=[0, 100],
                gridcolor="#1f1f26",
                linecolor="#27272f",
                tickfont=dict(size=9, color="#71717a", family="JetBrains Mono, monospace"),
            ),
            angularaxis=dict(
                gridcolor="#1f1f26",
                linecolor="#27272f",
                tickfont=dict(size=11, color="#d4d4d8"),
            ),
        ),
        showlegend=False,
        margin=dict(l=38, r=38, t=22, b=22),
    )

    strip = dbc.Row(chips, className="g-2")
    return fig, strip


@app.callback(
    [
        Output("volume-label", "children"),
        Output("simulator-results-row", "children"),
        Output("simulator-router-box", "children"),
    ],
    [
        Input("workload-profile", "value"),
        Input("volume-slider", "value"),
        Input("sim-max-budget", "value"),
        Input("sim-max-time", "value"),
        Input("router-mode", "value"),
    ] + FILTER_INPUTS + [Input("parcoords-brush-store", "data")],
)
def update_workload_simulator(
    profile_key, volume_tasks, max_budget, max_sim_time, router_mode,
    release_id, access, providers, efforts, search_text, max_cost, max_time, brush_ranges
):
    vol_label = f"{volume_tasks:,} tasks/mo"
    rel_models, _, _ = get_release_data(release_id)
    dff = filter_dataframe(rel_models, access, providers, efforts, search_text, max_cost, max_time, brush_ranges)

    if dff.empty:
        return vol_label, dbc.Col(html.Div("No models match current filters.", className="text-muted small")), ""

    weights = {k: v for k, v in WORKLOAD_PROFILES[profile_key]["weights"].items() if k in dff.columns}
    total_w = sum(weights.values()) or 1.0
    weights = {k: v / total_w for k, v in weights.items()}

    dff["weighted_score"] = sum(dff[col].fillna(0) * w for col, w in weights.items())
    dff["workload_cost"] = workload_cost_per_task(dff, weights)
    dff["monthly_cost"] = dff["workload_cost"] * volume_tasks

    # Apply optional Budget & Latency SLA guardrails
    has_time = get_release_controls(release_id)["has_time"]
    guard_note = None
    guarded = dff.copy()
    if max_budget is not None and max_budget > 0:
        guarded = guarded[guarded["monthly_cost"].notna() & (guarded["monthly_cost"] <= float(max_budget))]
    if max_sim_time is not None and max_sim_time > 0:
        if has_time:
            guarded = guarded[guarded["time_per_task_min"].notna() & (guarded["time_per_task_min"] <= float(max_sim_time))]
        else:
            guard_note = html.Div(
                "Max Min/Task is ignored: this release has no timing data.",
                className="text-warning small mt-2",
            )

    if guarded.empty:
        msg = html.Div(
            "No models satisfy your Max $/Mo and Max Min/Task guardrails — try raising the cap or loosening filters.",
            className="text-warning small py-2",
        )
        return vol_label, dbc.Col(msg), ""

    top5 = guarded.sort_values("weighted_score", ascending=False).head(5).reset_index(drop=True)

    cards = []
    for idx, row in top5.iterrows():
        dot = "access-dot-closed" if row["access_type"] == "Closed API" else "access-dot-open"
        time_txt = f"{row['time_per_task_min']:.0f} min/task" if pd.notna(row["time_per_task_min"]) else "—"
        cost_txt = f"~${row['monthly_cost']:,.0f}/mo" if pd.notna(row["monthly_cost"]) else "—/mo"
        cards.append(
            dbc.Col(
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span(f"#{idx + 1}", className="rank-number"),
                                html.Span(className=dot),
                            ],
                            className="d-flex justify-content-between align-items-center",
                        ),
                        html.Div(row["model_name"], className="rank-model text-truncate", title=row["model_name"]),
                        html.Div(f"{row['weighted_score']:.1f}", className="rank-score"),
                        html.Div(
                            f"{cost_txt}  ·  {time_txt}",
                            className="compare-chip-metrics",
                        ),
                    ],
                    className="rank-card rank-card-top" if idx == 0 else "rank-card",
                ),
                lg=True, md=4, sm=6,
            )
        )

    # ------------------------------------------------------------------
    # Best-of-Breed Hybrid Router (category-by-category routing)
    # ------------------------------------------------------------------
    routed_score = 0.0
    routed_cost_mo = 0.0
    route_pills = []
    for cat_key, w in sorted(weights.items(), key=lambda kv: kv[1], reverse=True):
        if w <= 0:
            continue
        sub = guarded.dropna(subset=[cat_key]).copy()
        cost_col = f"cat_cost_{cat_key}"
        # Price the category at what the model spent per task in it.
        sub["_cat_cost"] = sub[cost_col].fillna(sub["cost_per_task"]) if cost_col in sub.columns else sub["cost_per_task"]
        sub = sub.dropna(subset=["_cat_cost"])
        if sub.empty:
            continue
        if router_mode == "value":
            # Score per dollar (with slight preference for strong models: score^2 / cost)
            eff_metric = (sub[cat_key] ** 2) / sub["_cat_cost"].clip(lower=0.01)
            pick = sub.loc[eff_metric.idxmax()]
        else:
            pick = sub.loc[sub[cat_key].idxmax()]

        routed_score += pick[cat_key] * w
        routed_cost_mo += pick["_cat_cost"] * w * volume_tasks
        route_pills.append(
            html.Span(
                [
                    html.Span(f"{SHORT_LABELS.get(cat_key, cat_key)} ({int(round(w*100))}%)", className="router-pill-cat"),
                    html.Span("→", className="text-muted"),
                    html.Span(pick["model_name"], className="router-pill-model"),
                    html.Span(f"{pick[cat_key]:.1f} · {fmt_money(pick['_cat_cost'])}/task", className="mono small text-secondary"),
                ],
                className="router-pill",
            )
        )

    best_single = top5.iloc[0]
    score_delta = routed_score - best_single["weighted_score"]
    cost_delta = routed_cost_mo - best_single["monthly_cost"] if pd.notna(best_single["monthly_cost"]) else np.nan
    cost_delta_txt = (
        f"saves ${abs(cost_delta):,.0f}/mo" if pd.notna(cost_delta) and cost_delta < 0
        else (f"+${cost_delta:,.0f}/mo" if pd.notna(cost_delta) else "")
    )
    mode_label = "Max Accuracy" if router_mode == "accuracy" else "Best Value"

    router_box = html.Div(
        [
            html.Div(
                [
                    html.Div(
                        [
                            html.Span(f"HYBRID ROUTER · {mode_label.upper()}", className="insight-tag me-2"),
                            html.Span(
                                [
                                    html.Strong(f"{routed_score:.1f} weighted score"),
                                    html.Span(f" ({score_delta:+.1f} pts vs {best_single['model_name']})", className="text-secondary"),
                                    html.Span("  ·  ", className="text-muted"),
                                    html.Strong(f"~${routed_cost_mo:,.0f}/mo"),
                                    html.Span(f" ({cost_delta_txt})" if cost_delta_txt else "", style={"color": "#10b981" if pd.notna(cost_delta) and cost_delta < 0 else "#a1a1aa"}),
                                ],
                                className="small",
                            ),
                        ],
                        className="d-flex align-items-center flex-wrap gap-1 mb-2",
                    ),
                    html.Div(route_pills, className="d-flex flex-wrap gap-2"),
                    guard_note,
                ]
            )
        ],
        className="router-panel",
    )

    return vol_label, cards, router_box


if __name__ == "__main__":
    app.run(debug=True, port=8050)
