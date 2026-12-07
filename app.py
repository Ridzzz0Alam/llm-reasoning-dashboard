import json
import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, Input, Output, State, ctx, dash_table, dcc, html
import dash_bootstrap_components as dbc

import data_prep

if not all(os.path.exists(p) for p in (data_prep.PROCESSED_MODELS_PATH, data_prep.PROCESSED_CATS_PATH, data_prep.META_PATH)):
    data_prep.run_pipeline()

df_models = pd.read_csv(data_prep.PROCESSED_MODELS_PATH)
df_cats = pd.read_csv(data_prep.PROCESSED_CATS_PATH)
with open(data_prep.META_PATH, encoding="utf-8") as f:
    META = json.load(f)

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

ALL_PROVIDERS = sorted(df_models["provider"].unique())
ALL_MODEL_NAMES = df_models["model_name"].tolist()
MAX_COST_CEIL = float(np.ceil(df_models["cost_per_task"].max()))
MAX_TIME_CEIL = int(np.ceil(df_models["time_per_task_min"].max() / 10.0) * 10)
# Preset thresholds come from the data: the cheapest / fastest third of models.
BUDGET_COST = round(float(df_models["cost_per_task"].quantile(1 / 3)), 2)
FAST_TIME = float(np.ceil(df_models["time_per_task_min"].quantile(1 / 3)))


def _default_radar_models():
    """Top model overall, top open-weight model, and the cheapest cost-frontier model."""
    picks = [df_models.iloc[0]["model_name"]]
    open_df = df_models[df_models["access_type"] == "Open Weights"]
    if not open_df.empty:
        picks.append(open_df.iloc[0]["model_name"])
    frontier = df_models[df_models["pareto_cost"]].sort_values("cost_per_task")
    for name in frontier["model_name"]:
        if name not in picks:
            picks.append(name)
            break
    return picks


DEFAULT_RADAR_MODELS = _default_radar_models()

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


def filter_dataframe(df, access, providers, search_text, max_cost, max_time, brush_ranges):
    """Apply all toolbar filters + Parallel Coordinates brushed axis constraints."""
    dff = df.copy()
    if access != "All":
        dff = dff[dff["access_type"] == access]
    if providers:
        dff = dff[dff["provider"].isin(providers)]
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
                            lg=7, md=7,
                        ),
                        dbc.Col(
                            html.Div(
                                [
                                    html.Span(id="topbar-count-pill", className="status-pill me-2"),
                                    dbc.Button("Methodology", id="open-modal", className="btn-ghost me-2"),
                                    dbc.Button("Reset Filters", id="reset-btn", className="btn-ghost"),
                                ],
                                className="d-flex align-items-center justify-content-md-end flex-wrap gap-1 mt-2 mt-md-0",
                            ),
                            lg=5, md=5,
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
                        dbc.Button(f"Fast (≤ {FAST_TIME:g} min/task)", id="preset-fast", className="btn-preset"),
                        dbc.Button(f"Budget (≤ ${BUDGET_COST:g}/task)", id="preset-budget", className="btn-preset"),
                        html.Span(id="active-brush-indicator", className="ms-auto"),
                    ],
                    className="preset-bar mt-3 mb-2",
                ),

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
                                lg=3, md=4, sm=6, className="mb-2 mb-lg-0",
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
                                lg=3, md=4, sm=6, className="mb-2 mb-lg-0",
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
                                        marks={
                                            v: f"${v:g}"
                                            for v in sorted({0.1, round(MAX_COST_CEIL / 2), MAX_COST_CEIL})
                                        },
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
                                        marks={5: "5m", 30: "30m", 60: "60m", MAX_TIME_CEIL: f"{MAX_TIME_CEIL}m"},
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
                            children=dbc.Row(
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
                        ),

                        # TAB 2: Open vs Closed Gap & Cost Breakdown
                        dbc.Tab(
                            label="Open vs Closed & Cost Breakdown",
                            tab_id="tab-gap",
                            children=dbc.Row(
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
                        ),

                        # TAB 3: Workload Simulator & Multi-Axis Brush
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
                                                            "Choose your workload profile and monthly task volume to rank models by weighted category score and estimated spend.",
                                                            className="panel-subtitle",
                                                        ),
                                                    ]
                                                ),
                                                html.Div(
                                                    [
                                                        html.Div(
                                                            dcc.Dropdown(
                                                                id="workload-profile",
                                                                options=[
                                                                    {"label": v["label"], "value": k}
                                                                    for k, v in WORKLOAD_PROFILES.items()
                                                                ],
                                                                value="coding",
                                                                clearable=False,
                                                            ),
                                                            style={"width": "230px"},
                                                        ),
                                                        html.Div(
                                                            [
                                                                html.Div(
                                                                    [
                                                                        html.Span("Monthly Volume: ", className="control-label mb-0 d-inline"),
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
                                                            style={"width": "240px"},
                                                        ),
                                                    ],
                                                    className="d-flex align-items-center flex-wrap gap-3",
                                                ),
                                            ],
                                            className="panel-header",
                                        ),
                                        dbc.Row(id="simulator-results-row", className="g-2"),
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
                                html.Span(
                                    [
                                        html.Span(className="access-dot-closed me-1"),
                                        html.Span("Closed API", className="small text-secondary me-3"),
                                        html.Span(className="access-dot-open me-1"),
                                        html.Span("Open Weights", className="small text-secondary"),
                                    ],
                                    className="d-inline-flex align-items-center",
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
    Input("access-filter", "value"),
    Input("provider-filter", "value"),
    Input("search-input", "value"),
    Input("cost-slider", "value"),
    Input("time-slider", "value"),
]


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
        Output("search-input", "value"),
        Output("access-filter", "value"),
        Output("provider-filter", "value"),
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
    prevent_initial_call=True,
)
def apply_preset_or_reset(*_):
    trigger = ctx.triggered_id
    if trigger == "preset-closed":
        return "", "Closed API", [], MAX_COST_CEIL, MAX_TIME_CEIL, {}, "closed"
    if trigger == "preset-open":
        return "", "Open Weights", [], MAX_COST_CEIL, MAX_TIME_CEIL, {}, "open"
    if trigger == "preset-fast":
        return "", "All", [], MAX_COST_CEIL, FAST_TIME, {}, "fast"
    if trigger == "preset-budget":
        return "", "All", [], BUDGET_COST, MAX_TIME_CEIL, {}, "budget"
    return "", "All", [], MAX_COST_CEIL, MAX_TIME_CEIL, {}, "all"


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
    [Input("cost-slider", "value"), Input("time-slider", "value")],
)
def update_slider_labels(max_cost, max_time):
    return f"<= ${max_cost:g}", f"<= {max_time:g} min"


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
    State("parcoords-brush-store", "data"),
    prevent_initial_call=True,
)
def capture_parcoords_brush(restyle_data, current_store):
    if not restyle_data or not isinstance(restyle_data, list):
        return current_store or {}

    updated = dict(current_store or {})
    edits = restyle_data[0]
    if isinstance(edits, dict):
        for key, val in edits.items():
            if "constraintrange" in key:
                try:
                    dim_idx = int(key.split("[")[1].split("]")[0])
                    col_name = PARCOORDS_AXES[dim_idx][0]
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
def update_parcoords(access, providers, search_text, max_cost, max_time, brush_ranges):
    dff = filter_dataframe(df_models, access, providers, search_text, max_cost, max_time, {})

    if dff.empty:
        fig = go.Figure()
        fig.add_annotation(text="No models match current filters.", showarrow=False, font=dict(size=14, color="#71717a"))
        return base_layout(fig, height=320), "", ""

    access_num = dff["access_type"].map({"Open Weights": 0, "Closed API": 1})
    dimensions = []
    for col, label in PARCOORDS_AXES:
        dim = dict(
            label=label,
            values=dff[col],
            range=[float(df_models[col].min()), float(df_models[col].max())],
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
    access, providers, search_text, max_cost, max_time,
    brush_ranges, x_metric, y_metric, scatter_options, gap_mode
):
    dff = filter_dataframe(df_models, access, providers, search_text, max_cost, max_time, brush_ranges)

    c_df = dff[dff["access_type"] == "Closed API"]
    o_df = dff[dff["access_type"] == "Open Weights"]

    n_models = len(dff)
    topbar_text = f"{n_models} / {len(df_models)} models"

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
            if pd.notna(med_time) else "—",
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
        return topbar_text, kpis, empty_fig, empty_fig, empty_fig, []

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
    dff_cats = df_cats[df_cats["model_name"].isin(dff["model_name"])]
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

    return topbar_text, kpis, scatter_fig, gap_fig, cost_fig, table_data


@app.callback(
    Output("radar-model-select", "value"),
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
    Input("radar-model-select", "value"),
)
def update_radar(selected_models):
    categories = [SHORT_LABELS.get(k, CAT_LABELS[k]) for k in CAT_KEYS]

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
        row = df_models[df_models["model_name"] == model_name]
        if row.empty:
            continue
        r = row.iloc[0]
        vals = [r[c] for c in CAT_KEYS]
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
    [Output("volume-label", "children"), Output("simulator-results-row", "children")],
    [
        Input("workload-profile", "value"),
        Input("volume-slider", "value"),
    ] + FILTER_INPUTS + [Input("parcoords-brush-store", "data")],
)
def update_workload_simulator(
    profile_key, volume_tasks, access, providers, search_text, max_cost, max_time, brush_ranges
):
    vol_label = f"{volume_tasks:,} tasks/mo"
    dff = filter_dataframe(df_models, access, providers, search_text, max_cost, max_time, brush_ranges)

    if dff.empty:
        return vol_label, dbc.Col(html.Div("No models match current filters.", className="text-muted small"))

    weights = WORKLOAD_PROFILES[profile_key]["weights"]
    dff["weighted_score"] = sum(dff[col] * w for col, w in weights.items())
    dff["monthly_cost"] = dff["cost_per_task"] * volume_tasks

    top5 = dff.sort_values("weighted_score", ascending=False).head(5).reset_index(drop=True)

    cards = []
    for idx, row in top5.iterrows():
        dot = "access-dot-closed" if row["access_type"] == "Closed API" else "access-dot-open"
        time_txt = f"{row['time_per_task_min']:.0f} min/task" if pd.notna(row["time_per_task_min"]) else "—"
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
                            f"~${row['monthly_cost']:,.0f}/mo  ·  {time_txt}",
                            className="compare-chip-metrics",
                        ),
                    ],
                    className="rank-card rank-card-top" if idx == 0 else "rank-card",
                ),
                lg=True, md=4, sm=6,
            )
        )

    return vol_label, cards


if __name__ == "__main__":
    app.run(debug=True, port=8050)
