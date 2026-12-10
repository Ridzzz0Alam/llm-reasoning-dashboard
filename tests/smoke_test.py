"""
Smoke test for the dashboard: fires every server-side Dash callback, the way the
browser does, across all metric options, presets, filters and workload profiles.

Runs in-process through Flask's test client, so no server needs to be running.

    python tests/smoke_test.py

Exit code 0 = all callbacks returned 200; 1 = at least one failed.
"""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import app as dashboard  # noqa: E402

client = dashboard.app.server.test_client()


def get_json(path):
    resp = client.get(path)
    assert resp.status_code == 200, f"GET {path} -> {resp.status_code}"
    return resp.get_json()


layout = get_json("/_dash-layout")
deps = get_json("/_dash-dependencies")

# Initial property values for every component with an id.
initial = {}


def walk(node):
    if isinstance(node, dict):
        props = node.get("props", {})
        if isinstance(props.get("id"), str):
            for key, val in props.items():
                initial[(props["id"], key)] = val
        for val in (props.values() if "props" in node else node.values()):
            walk(val)
    elif isinstance(node, list):
        for item in node:
            walk(item)


walk(layout)

passed, failures = 0, []


def fire(label, dep, overrides=None, changed=None):
    global passed
    values = dict(initial)
    values.update(overrides or {})

    def props(items):
        return [
            {"id": i["id"], "property": i["property"], "value": values.get((i["id"], i["property"]))}
            for i in items
        ]

    outs = dep["output"].strip(".").split("...")
    outputs = [
        {"id": o.rsplit(".", 1)[0], "property": o.rsplit(".", 1)[1].split("@")[0]}
        for o in outs
    ]
    body = {
        "output": dep["output"],
        "outputs": outputs if len(outputs) > 1 else outputs[0],
        "inputs": props(dep["inputs"]),
        "state": props(dep["state"]),
        "changedPropIds": changed or [],
    }
    resp = client.post("/_dash-update-component", data=json.dumps(body), content_type="application/json")
    # 204 = callback chose not to update (PreventUpdate); also fine.
    if resp.status_code in (200, 204):
        passed += 1
        return resp.get_json() if resp.status_code == 200 else None
    failures.append(f"{label}: {dep['output'][:70]} -> HTTP {resp.status_code}")
    return None


def find(fragment):
    return next(d for d in deps if fragment in d["output"])


# 1. Every callback with the page's initial values.
for dep in deps:
    if not dep.get("clientside_function"):
        fire("initial", dep)

# 2. Main linked-views callback across metric pairs and filters.
main = find("scatter-graph.figure")
x_metrics = [o["value"] for o in dashboard.x_metric_options]
y_metrics = [o["value"] for o in dashboard.y_metric_options]
for x in x_metrics:
    for y in y_metrics:
        fire(f"x={x} y={y}", main, {("scatter-x-metric", "value"): x, ("scatter-y-metric", "value"): y})

filter_cases = [
    {("gap-chart-mode", "value"): "violin"},
    {("access-filter", "value"): "Open Weights"},
    {("access-filter", "value"): "Closed API"},
    {("search-input", "value"): "no-such-model-zzz"},  # empty result
    {("cost-slider", "value"): 0.1},
    {("time-slider", "value"): 5},
    {("scatter-options", "value"): []},
    {("provider-filter", "value"): [dashboard.ALL_PROVIDERS[0]]},
    {("parcoords-brush-store", "data"): {"cost_per_task": [0, 1]}},
]
for case in filter_cases:
    fire(str(case), main, case)

# 3. Workload simulator: every profile, plus an empty filter result.
sim = find("simulator-results-row")
for key in dashboard.WORKLOAD_PROFILES:
    fire(f"profile={key}", sim, {("workload-profile", "value"): key})
fire("simulator empty", sim, {("search-input", "value"): "no-such-model-zzz"})

# 4. Presets and reset buttons.
presets = find("active-preset-store.data")
for button in ["preset-all", "preset-closed", "preset-open", "preset-fast", "preset-budget", "reset-btn"]:
    fire(button, presets, {(button, "n_clicks"): 1}, [f"{button}.n_clicks"])

# 5. Parallel coordinates and radar edge cases.
fire("parcoords empty", find("parcoords-graph.figure"), {("search-input", "value"): "no-such-model-zzz"})
radar = next(d for d in deps if d["output"].startswith("..radar-graph"))
fire("radar none selected", radar, {("radar-model-select", "value"): []})

# 6. List Price Illusion, Lab Showdown, Effort filter, Simulator Guardrails, CSV Export, URL state.
illusion = find("illusion-graph.figure")
fire("illusion scatter", illusion, {("illusion-chart-mode", "value"): "scatter"})
fire("illusion efficiency", illusion, {("illusion-chart-mode", "value"): "efficiency"})
fire("illusion empty", illusion, {("search-input", "value"): "no-such-model-zzz"})
fire("effort filter", main, {("effort-filter", "value"): [dashboard.ALL_EFFORTS[0]]})
fire("sim guardrails", sim, {("sim-max-budget", "value"): 1500, ("sim-max-time", "value"): 30, ("router-mode", "value"): "value"})
fire("sim guardrails empty", sim, {("sim-max-budget", "value"): 1, ("sim-max-time", "value"): 1})
fire("csv export", find("download-csv.data"), {("export-csv-btn", "n_clicks"): 1}, ["export-csv-btn.n_clicks"])
fire("url hydrate", find("workspace-tabs.active_tab"), {("url", "search"): "?access=Open+Weights&tab=tab-illusion"})
fire("url sync", find("url.search"), {("access-filter", "value"): "Open Weights", ("workspace-tabs", "active_tab"): "tab-illusion"})

fire("url hydrate release", find("workspace-tabs.active_tab"),
     {("url", "search"): f"?release={dashboard.CACHED_RELEASES[-1]}&effort=high"})

# 7. Every cached release: switch to it, apply the controls it returns, then fire
#    every callback (and every preset) with those values.
release_sync = find("provider-filter.options")
for rel in dashboard.CACHED_RELEASES:
    ctrl = dashboard.get_release_controls(rel)
    switch = {
        ("release-select", "value"): rel,
        # A selection from another release, to check it gets pruned.
        ("radar-model-select", "value"): ["no-such-model-zzz"],
        ("provider-filter", "value"): ["no-such-provider-zzz"],
    }
    result = fire(f"switch to {rel}", release_sync, switch, ["release-select.value"])
    if result:
        resp = result["response"]
        radar_val = resp["radar-model-select"]["value"]
        if not radar_val or not set(radar_val) <= set(ctrl["model_names"]):
            failures.append(f"switch to {rel}: radar selection {radar_val} not valid for the release")
        if resp["provider-filter"]["value"]:
            failures.append(f"switch to {rel}: stale provider selection kept")
        if resp["cost-slider"]["max"] != ctrl["max_cost"] or resp["time-slider"]["value"] != ctrl["max_time"]:
            failures.append(f"switch to {rel}: slider limits not updated")
        notice = resp["release-notice"]["children"]
        if ctrl["has_time"] == bool(notice) or resp["time-slider"]["disabled"] == ctrl["has_time"]:
            failures.append(f"switch to {rel}: missing-time notice/disabled state wrong (has_time={ctrl['has_time']})")
        rel_values = {
            ("release-select", "value"): rel,
            ("radar-model-select", "value"): radar_val,
            ("cost-slider", "value"): resp["cost-slider"]["value"],
            ("time-slider", "value"): resp["time-slider"]["value"],
        }
    else:
        rel_values = {("release-select", "value"): rel}
    for dep in deps:
        if not dep.get("clientside_function"):
            fire(f"release {rel}", dep, rel_values)
    for button in ["preset-fast", "preset-budget", "reset-btn"]:
        fire(f"release {rel} {button}", presets, {**rel_values, (button, "n_clicks"): 1}, [f"{button}.n_clicks"])
    fire(f"release {rel} provider", main, {**rel_values, ("provider-filter", "value"): [ctrl["providers"][0]]})
    fire(f"release {rel} time x-axis", main, {**rel_values, ("scatter-x-metric", "value"): "time_per_task_min"})
    fire(f"release {rel} sim time cap", sim, {**rel_values, ("sim-max-time", "value"): 30})
    for key in dashboard.WORKLOAD_PROFILES:
        fire(f"release {rel} profile={key}", sim, {**rel_values, ("workload-profile", "value"): key})

# 8. Workload cost: an agentic-heavy mix must cost more than a reasoning-only mix
#    for a model with per-category costs (the router prices categories separately).
rel_models = dashboard.get_release_data(dashboard.DEFAULT_RELEASE)[0]
row = rel_models.dropna(subset=["cat_cost_long_agentic", "cat_cost_reasoning"]).head(1)
agentic = dashboard.workload_cost_per_task(row, {"long_agentic": 1.0}).iloc[0]
reasoning = dashboard.workload_cost_per_task(row, {"reasoning": 1.0}).iloc[0]
balanced = dashboard.workload_cost_per_task(row, dashboard.WORKLOAD_PROFILES["balanced"]["weights"]).iloc[0]
if not (agentic > reasoning and reasoning <= balanced <= agentic):
    failures.append(f"workload cost ordering wrong: agentic={agentic}, reasoning={reasoning}, balanced={balanced}")

# 9. Radar labels line up with the release's categories.
for rel in dashboard.CACHED_RELEASES:
    rel_models, _, rel_meta = dashboard.get_release_data(rel)
    fig, _ = dashboard.update_radar(rel_models["model_name"].head(2).tolist(), rel)
    expected = [dashboard.SHORT_LABELS.get(c["key"], c["label"]) for c in rel_meta["categories"] if c["key"] in rel_models.columns]
    theta = list(fig.data[0].theta)[:-1]
    if theta != expected:
        failures.append(f"radar labels for {rel}: {theta} != {expected}")

print(f"Data: LiveBench {dashboard.RELEASE_DATE}, {len(dashboard.df_models)} models; "
      f"cached releases: {', '.join(dashboard.CACHED_RELEASES)}")
print(f"{passed} callback calls passed, {len(failures)} failed")
for failure in failures:
    print("  FAIL", failure)
sys.exit(1 if failures else 0)
