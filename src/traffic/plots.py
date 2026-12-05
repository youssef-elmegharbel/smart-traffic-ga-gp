"""All figures. Each one is drawn from the result files written by the experiments."""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from traffic.levels import LEVEL_NAMES, load_levels
from traffic.integration import level_accuracy

# Colour follows the method, in every figure.
COLOURS = {"baseline": "#257de0", "actuated": "#f47230", "ga_level": "#00b894", "ga_single": "#f2a600",
           "gp": "#6a4ce2"}
SELECTOR_COLOUR, ACCENT, MUTED = "#ee7fac", "#257de0", "#b8c2cc"
LABELS = {"baseline": "Baseline (fixed)", "actuated": "SUMO actuated", "ga_level": "GA (per level)",
          "ga_single": "GA (medium plan)", "gp": "GP rule", "same_hour_last_week": "Same hour last week",
          "ridge": "Ridge", "rf": "Random forest", "lgbm": "LightGBM", "mlp": "Neural net",
          "average": "Average", "stacking": "Stacking", "oracle": "True volume"}
METRIC_TITLES = {"mean_delay": "Mean delay (s/vehicle)", "avg_wait": "Average waiting time (s)",
                 "avg_queue": "Average queue (vehicles)", "throughput": "Throughput (vehicles)",
                 "avg_travel_time": "Average travel time (s)", "max_wait": "Longest wait (s)"}

plt.rcParams.update({
    "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#c2c2c2", "axes.grid": True,
    "axes.axisbelow": True, "grid.color": "#e7e7e7", "text.color": "#191919", "axes.labelcolor": "#666666",
    "xtick.color": "#666666", "ytick.color": "#666666", "font.size": 9, "legend.frameon": False,
})


def label(method: str) -> str:
    if method.startswith("selector_"):
        source = method.removeprefix("selector_")
        return f"Selector: {LABELS.get(source, source)}"
    return LABELS.get(method, method)


def colour(method: str) -> str:
    return SELECTOR_COLOUR if method.startswith("selector_") else COLOURS.get(method, MUTED)


def _save(fig, settings, name: str):
    out = settings.paths.results_dir / "plots"
    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def _methods(values) -> list:
    present = set(values)
    return [m for m in COLOURS if m in present] + sorted(present - set(COLOURS))


def _errors(table: pd.DataFrame):
    return np.nan_to_num(np.array([table["mean"] - table["ci_lo"], table["ci_hi"] - table["mean"]])).clip(0)


def methods_by_load(settings, test_set: str):
    """Mean and 95% CI of each traffic metric: grouped by load (A, B) or per method (C)."""
    by = "overall" if test_set == "test_C" else "level"
    summary = pd.read_csv(settings.paths.results_dir / "eval" / f"{test_set}_summary_by_{by}.csv")
    methods = _methods(summary["method"])
    horizontal = by == "overall"
    fig, axes = plt.subplots(2, 3, figsize=(14, 8 if horizontal else 6.5), sharey=horizontal)
    for ax, (metric, title) in zip(axes.flat, METRIC_TITLES.items()):
        data = summary[summary["metric"] == metric]
        if horizontal:
            table = data.set_index("method").reindex(methods)
            y = np.arange(len(methods))
            ax.barh(y, table["mean"], xerr=_errors(table), color=[colour(m) for m in methods], height=0.75)
            ax.set_yticks(y, [label(m) for m in methods])
            ax.grid(axis="y", visible=False)
        else:
            groups = [g for g in (*LEVEL_NAMES, "varying") if g in set(data["level"])]
            width = 0.8 / len(methods)
            for i, method in enumerate(methods):
                table = data[data["method"] == method].set_index("level").reindex(groups)
                x = np.arange(len(groups)) + (i - (len(methods) - 1) / 2) * width
                ax.bar(x, table["mean"], width * 0.9, yerr=_errors(table), color=colour(method),
                       label=label(method), error_kw={"lw": 0.8})
            ax.set_xticks(np.arange(len(groups)), ["changing" if g == "varying" else g for g in groups])
            ax.grid(axis="x", visible=False)
        ax.set_title(title)
    if horizontal:
        axes.flat[0].invert_yaxis()
    else:
        fig.legend(*axes.flat[0].get_legend_handles_labels(), loc="upper center", ncol=len(methods),
                   bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f"{test_set.replace('_', ' ')}: mean and 95% CI over seeds", y=1.05)
    fig.tight_layout()
    return _save(fig, settings, f"methods_by_load_{test_set}.png")


def queue_over_time(settings, test_set: str):
    """Queue length through one representative episode, one line per method."""
    series = np.load(settings.paths.results_dir / "eval" / "series" / f"{test_set}.npz")
    keys = [k.split("|") for k in series.files]
    names = sorted({k[0] for k in keys})
    wanted = {"test_A": "A_heavy_ns_heavy", "test_B": "B_changing", "test_C": "C_weekday"}[test_set]
    name = next((n for n in names if n.startswith(wanted)), names[0])
    methods = _methods(k[2] for k in keys if k[0] == name)
    if test_set == "test_C":
        methods = [m for m in methods if not m.startswith("selector_") or m == "selector_stacking"]
    window = 900 if test_set == "test_C" else 60
    fig, ax = plt.subplots(figsize=(11, 4))
    for method in methods:
        seed = next(k[1] for k in keys if k[0] == name and k[2] == method)
        values = pd.Series(series[f"{name}|{seed}|{method}"]).rolling(window, min_periods=1).mean()
        minutes = np.arange(len(values)) / 60
        ax.plot(minutes / 15 if test_set == "test_C" else minutes, values, color=colour(method), lw=1.8,
                label=label(method))
    ax.set_xlabel("hour of the replayed day" if test_set == "test_C" else "measured time (minutes)")
    ax.set_ylabel(f"halting vehicles ({window} s rolling mean)")
    ax.set_title(f"Queue over time: {name}, one seed")
    ax.legend(ncol=len(methods), loc="upper left", bbox_to_anchor=(0, -0.18))
    return _save(fig, settings, f"queue_over_time_{test_set}.png")


def fitness_curves(settings):
    """GA (per level) and GP fitness over generations; shading spans the independent runs."""
    results = settings.paths.results_dir
    panels = [(f"GA, {level} demand", sorted(results.glob(f"ga/logbook_{level}_*.csv"))) for level in LEVEL_NAMES]
    panels.append(("GP (training subset changes each generation)", sorted(results.glob("gp/logbook_*.csv"))))
    if not all(files for _, files in panels):
        raise FileNotFoundError("GA or GP logbooks are missing")
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    for ax, (title, files) in zip(axes, panels):
        runs = [pd.read_csv(f).set_index("gen") for f in files]
        for column, name, hue in (("min", "best in population", ACCENT), ("avg", "population average", "#f47230")):
            table = pd.concat([r[column] for r in runs], axis=1)
            ax.plot(table.index, table.mean(axis=1), color=hue, lw=2, label=name)
            ax.fill_between(table.index, table.min(axis=1), table.max(axis=1), color=hue, alpha=0.18, lw=0)
        ax.set_title(title)
        ax.set_xlabel("generation")
    axes[0].set_ylabel("fitness (lower is better)")
    axes[0].legend()
    fig.tight_layout()
    return _save(fig, settings, "fitness_curves.png")


def _hbar(ax, names, values, highlight="stacking", fmt="{:.0f}"):
    bars = ax.barh(np.arange(len(names)), values, color=[ACCENT if n == highlight else MUTED for n in names],
                   height=0.75)
    ax.set_yticks(np.arange(len(names)), [LABELS.get(n, n) for n in names])
    ax.bar_label(bars, labels=[fmt.format(v) for v in values], padding=3, color="#191919")
    ax.margins(x=0.14)
    ax.grid(axis="y", visible=False)
    ax.invert_yaxis()


def ensemble_vs_models(settings):
    metrics = pd.read_csv(settings.paths.results_dir / "ensemble" / "metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8), sharey=True)
    for ax, column in zip(axes, ("mae", "rmse")):
        _hbar(ax, list(metrics["model"]), list(metrics[column]))
        ax.set_title(f"{column.upper()} on the test year (vehicles/h, lower is better)")
    fig.tight_layout()
    return _save(fig, settings, "ensemble_vs_models.png")


def _predictions(settings) -> pd.DataFrame:
    return pd.read_csv(settings.paths.results_dir / "ensemble" / "test_predictions.csv", index_col="time",
                       parse_dates=["time"])


def pred_vs_actual(settings):
    pred = _predictions(settings)
    fig, (left, right) = plt.subplots(1, 2, figsize=(14, 4), gridspec_kw={"width_ratios": [2.4, 1]})
    # two weeks from the middle of the test period; gaps in the data stay as gaps
    start = pred.index[len(pred) // 2].normalize()
    part = pred[start: start + pd.Timedelta(days=14)].asfreq("h")
    left.plot(part.index, part["actual"], color="#191919", lw=1.6, label="Actual")
    left.plot(part.index, part["stacking"], color=ACCENT, lw=1.4, label="Stacking")
    left.set_ylabel("vehicles/h")
    left.set_title("Two weeks of the test year")
    left.legend()
    left.tick_params(axis="x", rotation=30)
    right.scatter(pred["actual"], pred["stacking"], s=3, alpha=0.25, color=ACCENT)
    top = max(pred["actual"].max(), pred["stacking"].max())
    right.plot([0, top], [0, top], color="#666666", lw=1)
    right.set_xlabel("actual (vehicles/h)")
    right.set_ylabel("predicted")
    right.set_title("All test hours")
    fig.tight_layout()
    return _save(fig, settings, "pred_vs_actual.png")


def error_by_hour(settings):
    pred = _predictions(settings)
    fig, ax = plt.subplots(figsize=(10, 4))
    for name, hue in (("same_hour_last_week", "#f2a600"), ("rf", "#00b894"), ("lgbm", "#f47230"),
                      ("mlp", "#6a4ce2"), ("stacking", ACCENT)):
        if name in pred:
            mae = (pred[name] - pred["actual"]).abs().groupby(pred.index.hour).mean()
            ax.plot(mae.index, mae, color=hue, lw=2, label=LABELS[name])
    ax.set_xlabel("hour of day being predicted")
    ax.set_ylabel("mean absolute error (vehicles/h)")
    ax.set_title("Prediction error by hour of day, test year")
    ax.legend(ncol=5)
    return _save(fig, settings, "error_by_hour.png")


def feature_importance(settings):
    table = pd.read_csv(settings.paths.results_dir / "ensemble" / "feature_importance.csv").head(12)
    fig, ax = plt.subplots(figsize=(8, 4.2))
    share = 100 * table["gain"] / pd.read_csv(
        settings.paths.results_dir / "ensemble" / "feature_importance.csv")["gain"].sum()
    _hbar(ax, list(table["feature"]), list(share), highlight=None, fmt="{:.1f}%")
    ax.set_title("LightGBM feature importance (share of total gain)")
    return _save(fig, settings, "feature_importance.png")


def level_accuracy_chart(settings):
    pred = _predictions(settings)
    levels = load_levels(settings.paths.results_dir / "levels.json")
    accuracy = level_accuracy(pred.drop(columns="actual"), pred["actual"], levels)
    accuracy.rename_axis("model").rename("accuracy").to_csv(
        settings.paths.results_dir / "ensemble" / "level_accuracy.csv")
    fig, ax = plt.subplots(figsize=(8, 3.6))
    _hbar(ax, list(accuracy.index), list(100 * accuracy), fmt="{:.1f}%")
    ax.set_title("Test hours where the predicted demand level is correct")
    return _save(fig, settings, "level_accuracy.png")


def make_all(settings) -> list:
    """Draw every figure whose input files exist; report the ones that are skipped."""
    jobs = [(f"methods_by_load {t}", lambda t=t: methods_by_load(settings, t))
            for t in ("test_A", "test_B", "test_C")]
    jobs += [(f"queue_over_time {t}", lambda t=t: queue_over_time(settings, t))
             for t in ("test_A", "test_B", "test_C")]
    jobs += [(f.__name__, lambda f=f: f(settings)) for f in
             (fitness_curves, ensemble_vs_models, pred_vs_actual, error_by_hour, feature_importance,
              level_accuracy_chart)]
    made = []
    for name, job in jobs:
        try:
            made.append(job())
        except FileNotFoundError as missing:
            print(f"skipped {name}: {missing}")
    return made
