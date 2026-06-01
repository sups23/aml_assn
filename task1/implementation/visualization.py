"""
Visualization functions for all tasks.
Generates and saves publication-quality plots (300 DPI).
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.metrics import roc_curve, auc
from skfuzzy import control as ctrl

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RESULTS_DIR = os.path.join(_BASE, "outputs")
PLOTS_DIR = os.path.join(RESULTS_DIR, "plots")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
DATA_DIR = os.path.join(_BASE, "data")

STYLE = {
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "axes.grid": True,
    "grid.alpha": 0.3,
    "font.size": 11,
    "axes.titlesize": 13,
    "axes.labelsize": 12,
    "legend.fontsize": 9,
}

sns.set_style("whitegrid")
plt.rcParams.update(STYLE)


def _save(fig, dirname, filename, dpi=300):
    """Save figure to results/plots/<dirname>/<filename>."""
    outdir = os.path.join(PLOTS_DIR, dirname)
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, filename)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


# ──────────────────────────────────────────────────────────────────────
#  TASK 1A: GP Regression Plots
# ──────────────────────────────────────────────────────────────────────

def plot_prediction_vs_actual(test_results, y_test, dirname="gp_regression"):
    """5-panel figure: prediction vs actual scatter, one per kernel, with identity line and ±2σ bands."""
    gp_keys = [k for k in test_results if "y_std" in test_results[k]]

    n = len(gp_keys)
    if n == 0:
        return None

    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if n == 1:
        axes = [axes]
    axes = np.atleast_1d(axes).flatten()

    for idx, name in enumerate(gp_keys):
        ax = axes[idx]
        m = test_results[name]
        y_pred = m["y_pred"]
        y_std = m["y_std"]

        ax.errorbar(y_test, y_pred, yerr=2 * y_std, fmt="o", alpha=0.4,
                     markersize=3, capsize=0, color="#1f77b4", markeredgewidth=0)
        lims = [min(y_test.min(), y_pred.min()), max(y_test.max(), y_pred.max())]
        ax.plot(lims, lims, "r--", linewidth=1.2, label="Identity")
        ax.set_xlabel("Actual Duration (min)")
        ax.set_ylabel("Predicted Duration (min)")
        ax.set_title(name)
        ax.legend(fontsize=8, loc="upper left")

    for idx in range(n, len(axes)):
        fig.delaxes(axes[idx])

    fig.tight_layout()
    _save(fig, dirname, "02_prediction_vs_actual.png")
    return fig


def plot_residual_distributions(test_results, y_test, dirname="gp_regression"):
    """Residual histogram + KDE overlaid for all kernels."""
    fig, ax = plt.subplots(figsize=(10, 5))

    gp_keys = [k for k in test_results if test_results[k].get("y_std") is not None]
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, max(len(gp_keys), 1)))

    for idx, name in enumerate(gp_keys):
        m = test_results[name]
        residuals = y_test - m["y_pred"]
        ax.hist(residuals, bins=30, density=True, alpha=0.3, color=colors[idx], label=name)

    ax.set_xlabel("Residual (Actual − Predicted) [min]")
    ax.set_ylabel("Density")
    ax.set_title("Residual Distributions — All Kernels")
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    _save(fig, dirname, "02_residual_distributions.png")
    return fig


def plot_kernel_vs_baseline(test_results, baseline_results, dirname="gp_regression"):
    """Grouped bar chart comparing RMSE, MAE, R² across kernels and baselines."""
    metrics_names = ["RMSE", "MAE", "R2"]
    metric_keys = ["rmse", "mae", "r2"]

    rows = []
    for name, m in test_results.items():
        if "y_std" in m:
            rows.append({"Model": name, "Type": "GP", **{k: m[k] for k in metric_keys}})
    for name, m in baseline_results.items():
        rows.append({"Model": name, "Type": "Baseline", **{k: m.get(k) for k in metric_keys}})
    df = pd.DataFrame(rows).dropna()

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))

    for ax, mname, mkey in zip(axes, metrics_names, metric_keys):
        df_sorted = df.sort_values(mkey)
        bars = ax.barh(df_sorted["Model"], df_sorted[mkey], color=["#1f77b4" if t == "GP" else "#ff7f0e" for t in df_sorted["Type"]])
        ax.set_xlabel(mname)
        ax.set_title(mname)
        for bar, val in zip(bars, df_sorted[mkey]):
            ax.text(bar.get_width() + 0.01 * df_sorted[mkey].max(), bar.get_y() + bar.get_height() / 2,
                    f"{val:.3f}", va="center", fontsize=8)

    fig.tight_layout()
    _save(fig, dirname, "02_kernel_vs_baseline.png")
    return fig


def plot_confidence_intervals(test_results, y_test, top_n=50, dirname="gp_regression"):
    """Confidence interval plot: top N test points sorted by y_true with ±2σ bands."""
    best_name = None
    best_rmse = float("inf")
    for name, m in test_results.items():
        if m.get("y_std") is not None and m.get("rmse", float("inf")) < best_rmse:
            best_rmse = m["rmse"]
            best_name = name

    if best_name is None:
        return None

    m = test_results[best_name]
    sort_idx = np.argsort(y_test)[:top_n]

    fig, ax = plt.subplots(figsize=(12, 5))
    x = np.arange(top_n)
    ax.plot(x, y_test[sort_idx], "k-", linewidth=1.2, label="Actual")
    ax.plot(x, m["y_pred"][sort_idx], "b-", linewidth=1.2, label="Predicted")
    ax.fill_between(x,
                     m["y_pred"][sort_idx] - 2 * m["y_std"][sort_idx],
                     m["y_pred"][sort_idx] + 2 * m["y_std"][sort_idx],
                     alpha=0.2, color="blue", label="±2σ CI")
    ax.set_xlabel("Test Point Index (sorted by y_true)")
    ax.set_ylabel("Duration (min)")
    ax.set_title(f"Confidence Intervals — {best_name} (RMSE={best_rmse:.3f})")
    ax.legend(fontsize=9)
    fig.tight_layout()
    _save(fig, dirname, "02_confidence_intervals.png")
    return fig


# ──────────────────────────────────────────────────────────────────────
#  TASK 1B: GP Classification Plots
# ──────────────────────────────────────────────────────────────────────

def plot_confusion_matrices(test_results, y_test, class_names, dirname="gp_classification"):
    """3×3 confusion matrix heatmap per kernel."""
    gp_keys = [k for k in test_results if "confusion_matrix" in test_results[k]]
    n = len(gp_keys)
    if n == 0:
        return None

    cols = min(n, 2)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(6 * cols, 5 * rows))
    if n == 1:
        axes = [axes]
    axes = np.atleast_1d(axes).flatten()

    for idx, name in enumerate(gp_keys):
        ax = axes[idx]
        cm = np.array(test_results[name]["confusion_matrix"])
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax,
                     xticklabels=class_names, yticklabels=class_names, cbar=False)
        ax.set_title(name)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")

    for idx in range(n, len(axes)):
        fig.delaxes(axes[idx])

    fig.tight_layout()
    _save(fig, dirname, "03_confusion_matrices.png")
    return fig


def plot_roc_curves(test_results, y_test, class_names, dirname="gp_classification"):
    """OvR ROC curves: one curve per class, per kernel on single figure."""
    gp_keys = [k for k in test_results if "y_prob" in test_results[k]]
    if len(gp_keys) == 0:
        return None

    n_classes = len(class_names)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n_classes, 1)))

    fig, axes = plt.subplots(1, min(len(gp_keys), 4), figsize=(5 * min(len(gp_keys), 4), 4.5))
    if len(gp_keys) == 1:
        axes = [axes]
    axes_to_use = axes[:len(gp_keys)]

    for ax, name in zip(axes_to_use, gp_keys):
        y_prob = np.array(test_results[name]["y_prob"])
        for c in range(n_classes):
            y_bin = (y_test == c).astype(int)
            fpr, tpr, _ = roc_curve(y_bin, y_prob[:, c])
            roc_auc = auc(fpr, tpr)
            ax.plot(fpr, tpr, color=colors[c], label=f"{class_names[c]} (AUC={roc_auc:.3f})")
        ax.plot([0, 1], [0, 1], "k--", linewidth=0.8)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title(f"ROC — {name}")
        ax.legend(fontsize=7, loc="lower right")

    for idx in range(len(gp_keys), len(axes)):
        fig.delaxes(axes[idx])

    fig.tight_layout()
    _save(fig, dirname, "03_roc_curves.png")
    return fig


def plot_f1_comparison(test_results, baseline_results, class_names, dirname="gp_classification"):
    """Per-class F1 grouped bar chart (kernels + baselines)."""
    rows = []
    for name, m in test_results.items():
        if "f1_per_class" in m:
            for c, f1 in enumerate(m["f1_per_class"]):
                rows.append({"Model": name, "Class": class_names[c], "F1": f1, "Type": "GP"})
    for name, m in baseline_results.items():
        if "f1_per_class" in m:
            for c, f1 in enumerate(m["f1_per_class"]):
                rows.append({"Model": name, "Class": class_names[c], "F1": f1, "Type": "Baseline"})
    df = pd.DataFrame(rows)
    if df.empty:
        return None

    n_models = df["Model"].nunique()
    fig, ax = plt.subplots(figsize=(max(8, n_models * 1.5), 5))

    pivot = df.pivot(index="Model", columns="Class", values="F1")
    pivot.plot(kind="bar", ax=ax, colormap="Set2", edgecolor="black", linewidth=0.5)
    ax.set_ylabel("F1 Score")
    ax.set_title("Per-Class F1 Score Comparison")
    ax.set_ylim(0, 1)
    ax.legend(title="Class", fontsize=9)
    ax.tick_params(axis="x", rotation=30)

    fig.tight_layout()
    _save(fig, dirname, "03_f1_comparison.png")
    return fig


def plot_pca_decision_boundaries(test_results, X_test, y_test, class_names, dirname="gp_classification"):
    """PCA-reduced 2D projection with decision regions."""
    gp_keys = [k for k in test_results if "y_pred" in test_results[k]]
    if len(gp_keys) == 0:
        return None

    pca = PCA(n_components=2)
    X_2d = pca.fit_transform(X_test)

    n = len(gp_keys)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4.5 * rows))
    if n == 1:
        axes = [axes]
    axes = np.atleast_1d(axes).flatten()

    colors = ["#1f77b4", "#ff7f0e", "#2ca02c"]

    for idx, name in enumerate(gp_keys):
        ax = axes[idx]
        y_pred = np.array(test_results[name]["y_pred"])
        for c in range(len(class_names)):
            mask = y_pred == c
            ax.scatter(X_2d[mask, 0], X_2d[mask, 1], c=colors[c], label=class_names[c],
                        alpha=0.5, s=10, edgecolors="none")
        ax.set_title(f"Predictions — {name}")
        ax.set_xlabel(f"PC1 ({pca.explained_variance_ratio_[0]:.1%})")
        ax.set_ylabel(f"PC2 ({pca.explained_variance_ratio_[1]:.1%})")
        ax.legend(fontsize=7)

    for idx in range(n, len(axes)):
        fig.delaxes(axes[idx])

    fig.tight_layout()
    _save(fig, dirname, "03_pca_decision_boundaries.png")
    return fig


# ──────────────────────────────────────────────────────────────────────
#  TASK 1C: Bayesian Network Plots
# ──────────────────────────────────────────────────────────────────────

def plot_bn_dag(model, edges, dirname="bayesian_network"):
    """Plot the learned Bayesian Network DAG."""
    import networkx as nx

    G = nx.DiGraph()
    G.add_edges_from(edges)
    n_nodes = len(G.nodes())

    fig, ax = plt.subplots(figsize=(max(8, n_nodes * 1.2), max(6, n_nodes * 0.9)))

    pos = nx.spring_layout(G, seed=42, k=2.5, iterations=100)
    node_sizes = [2500] * n_nodes

    nx.draw_networkx_nodes(G, pos, ax=ax, node_size=node_sizes, node_color="#4C72B0", alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#888888", arrows=True, arrowsize=18,
                            arrowstyle="-|>", node_size=2500, width=1.5)
    nx.draw_networkx_labels(G, pos, ax=ax, font_size=9, font_color="white", font_weight="bold")

    ax.set_title(f"Learned Bayesian Network DAG ({n_nodes} nodes, {len(edges)} edges)")
    ax.axis("off")
    fig.tight_layout()
    _save(fig, dirname, "04_bn_dag.png")
    return fig


def plot_inference_queries(queries, dirname="bayesian_network"):
    """Bar charts for inference query results."""
    n = len(queries)
    cols = min(n, 3)
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(5 * cols, 4 * rows))
    if n == 1:
        axes = [axes]
    axes = np.atleast_1d(axes).flatten()

    for idx, q in enumerate(queries):
        ax = axes[idx]
        states = list(q["result"].keys())
        probs = list(q["result"].values())
        colors = plt.cm.viridis(np.linspace(0.2, 0.9, len(states)))
        bars = ax.bar(states, probs, color=colors, edgecolor="black", linewidth=0.5)
        ax.set_title(q["id"])
        ax.set_ylabel("Probability")
        ax.tick_params(axis="x", rotation=30)
        for bar, prob in zip(bars, probs):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{prob:.3f}", ha="center", fontsize=9)

    for idx in range(n, len(axes)):
        fig.delaxes(axes[idx])

    fig.suptitle("Key Inference Queries", fontsize=14, y=1.02)
    fig.tight_layout()
    _save(fig, dirname, "04_bn_inference_queries.png")
    return fig


# ──────────────────────────────────────────────────────────────────────
#  EDA / Phase 1 Plots
# ──────────────────────────────────────────────────────────────────────

def plot_eda_distributions(eda, df_sample=None, dirname="eda"):
    """Distribution plots for key dataset features."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 9))
    axes = axes.flatten()

    if "ride_status_counts" in eda:
        counts = eda["ride_status_counts"]
        axes[0].bar(counts.keys(), counts.values(), color="#1f77b4")
        axes[0].set_title("Ride Status Distribution")
        axes[0].tick_params(axis="x", rotation=45)

    if "traffic_level_counts" in eda:
        counts = eda["traffic_level_counts"]
        axes[1].bar(counts.keys(), counts.values(), color="#ff7f0e")
        axes[1].set_title("Traffic Level Distribution")

    if "ride_type_counts" in eda:
        counts = eda["ride_type_counts"]
        axes[2].bar(counts.keys(), counts.values(), color="#2ca02c")
        axes[2].set_title("Ride Type Distribution")
        axes[2].tick_params(axis="x", rotation=45)

    if "weather_counts" in eda:
        counts = eda["weather_counts"]
        axes[3].bar(counts.keys(), counts.values(), color="#d62728")
        axes[3].set_title("Weather Condition Distribution")
        axes[3].tick_params(axis="x", rotation=45)

    if "event_flag_counts" in eda:
        counts = eda["event_flag_counts"]
        axes[4].bar(list(counts.keys())[:6], list(counts.values())[:6], color="#9467bd")
        axes[4].set_title("Event Flag Distribution (Top 6)")
        axes[4].tick_params(axis="x", rotation=45)

    axes[5].axis("off")

    fig.tight_layout()
    _save(fig, dirname, "01_eda_distributions.png")
    return fig


def plot_correlation_matrix(df, numeric_cols, dirname="eda"):
    """Correlation heatmap for numeric features."""
    corr = df[numeric_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
                center=0, square=True, ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix")
    fig.tight_layout()
    _save(fig, dirname, "01_correlation_matrix.png")
    return fig


def plot_cyclic_encoding(hours=None, dirname="eda"):
    """Visualize cyclic hour encoding."""
    if hours is None:
        hours = np.arange(24)

    fig, ax = plt.subplots(figsize=(7, 7))
    h_sin = np.sin(2 * np.pi * hours / 24)
    h_cos = np.cos(2 * np.pi * hours / 24)

    ax.scatter(h_sin, h_cos, c=hours, cmap="twilight_shifted", s=100, edgecolors="black")
    for i, h in enumerate(hours):
        ax.annotate(f"{h}:00", (h_sin[i], h_cos[i]), fontsize=7,
                     textcoords="offset points", xytext=(8, 8))
    ax.add_patch(plt.Circle((0, 0), 1, fill=False, color="gray", linestyle="--"))
    ax.set_xlabel("sin(hour × 2π/24)")
    ax.set_ylabel("cos(hour × 2π/24)")
    ax.set_title("Cyclic Hour Encoding")
    ax.set_aspect("equal")
    fig.tight_layout()
    _save(fig, dirname, "01_cyclic_encoding.png")
    return fig


def plot_zone_distribution(zone_counts, dirname="eda"):
    """Bar chart of pickup zone frequencies."""
    fig, ax = plt.subplots(figsize=(10, 5))
    zones = zone_counts.index.tolist()
    counts = zone_counts.values.tolist()
    colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(zones)))
    ax.barh(zones[::-1], counts[::-1], color=colors[::-1])
    ax.set_xlabel("Number of Pickups")
    ax.set_title("Pickup Zone Frequency Distribution")
    fig.tight_layout()
    _save(fig, dirname, "01_zone_distribution.png")
    return fig


def plot_weather_severity(weather_data, dirname="eda"):
    """Weather severity scatter or bar chart."""
    if isinstance(weather_data, dict):
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.bar(weather_data.keys(), weather_data.values(), color="#d62728")
        ax.set_ylabel("Severity Score")
        ax.set_title("Weather Severity Scoring")
        ax.tick_params(axis="x", rotation=45)
        fig.tight_layout()
        _save(fig, dirname, "01_weather_severity.png")
        return fig
    return None


def plot_temporal_analysis(df, dirname="eda"):
    """Hourly and daily ride demand patterns."""
    if "hour_sin" not in df.columns:
        return None

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    hours = df["request_timestamp"].dt.hour if "request_timestamp" in df.columns else df["hour_raw"] if "hour_raw" in df.columns else None
    if hours is not None:
        hourly = hours.value_counts().sort_index()
        axes[0].bar(hourly.index, hourly.values, color="#1f77b4")
        axes[0].set_xlabel("Hour of Day")
        axes[0].set_ylabel("Ride Count")
        axes[0].set_title("Hourly Ride Demand")

    days = df["request_timestamp"].dt.dayofweek if "request_timestamp" in df.columns else df["day_raw"] if "day_raw" in df.columns else None
    if days is not None:
        day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
        daily = days.value_counts().sort_index()
        axes[1].bar([day_names[int(i)] for i in daily.index], daily.values, color="#ff7f0e")
        axes[1].set_xlabel("Day of Week")
        axes[1].set_ylabel("Ride Count")
        axes[1].set_title("Daily Ride Demand")

    fig.tight_layout()
    _save(fig, dirname, "01_temporal_analysis.png")
    return fig


# ──────────────────────────────────────────────────────────────────────
#  TASK 2A: FLC Plots
# ──────────────────────────────────────────────────────────────────────

def plot_flc_membership_functions(flc_sim=None, dirname="flc"):
    """4-panel membership function plots for FLC inputs and output."""
    if flc_sim is None:
        try:
            flc_sim = joblib.load(os.path.join(MODELS_DIR, "flc_sim.joblib"))
        except Exception:
            return None

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    try:
        ctrl_sys = flc_sim.ctrl
        for ax, var_name, title in zip(
            axes[:3],
            ["traffic", "weather", "demand"],
            ["Traffic Level Index", "Weather Severity", "Demand Index"]
        ):
            var = ctrl_sys.get_var(var_name)
            for term_name in var.terms:
                ax.plot(var.universe, var[term_name].mf, linewidth=1.5, label=term_name)
            ax.set_xlabel(var_name.capitalize())
            ax.set_ylabel("Membership")
            ax.set_title(title)
            ax.legend(fontsize=7)
            ax.set_ylim(0, 1.05)

        var = ctrl_sys.get_var("surge")
        for term_name in var.terms:
            axes[3].plot(var.universe, var[term_name].mf, linewidth=1.5, label=term_name)
        axes[3].set_xlabel("Surge Multiplier")
        axes[3].set_ylabel("Membership")
        axes[3].set_title("Surge Multiplier Output")
        axes[3].legend(fontsize=7)
        axes[3].set_ylim(0, 1.05)
    except Exception:
        pass

    fig.tight_layout()
    _save(fig, dirname, "05_membership_functions.png")
    return fig


def plot_flc_control_surfaces(flc_sim=None, dirname="flc"):
    """3D control surface plots for FLC."""
    if flc_sim is None:
        try:
            flc_sim = joblib.load(os.path.join(MODELS_DIR, "flc_sim.joblib"))
        except Exception:
            return None

    names_to_vary = [("traffic", "weather", (0, 100, 0.0, 1.0)),
                     ("traffic", "demand", (0, 100, 0, 100)),
                     ("weather", "demand", (0.0, 1.0, 0, 100))]
    fixed_vals = {"traffic": 50, "weather": 0.3, "demand": 50}

    fig = plt.figure(figsize=(15, 5))
    try:
        ctrl_sys = flc_sim.ctrl
        from mpl_toolkits.mplot3d import Axes3D

        for idx, (xvar, yvar, bounds) in enumerate(names_to_vary):
            ax = fig.add_subplot(1, 3, idx + 1, projection="3d")
            x_vals = np.linspace(bounds[0], bounds[1], 30)
            y_vals = np.linspace(bounds[2], bounds[3], 30)
            X, Y = np.meshgrid(x_vals, y_vals)
            Z = np.zeros_like(X)

            for i in range(len(x_vals)):
                for j in range(len(y_vals)):
                    sim2 = ctrl.ControlSystemSimulation(ctrl_sys)
                    args = {xvar: X[j, i], yvar: Y[j, i]}
                    for k, v in fixed_vals.items():
                        if k not in args:
                            args[k] = v
                    try:
                        for k, v in args.items():
                            sim2.input[k] = v
                        sim2.compute()
                        Z[j, i] = sim2.output["surge"]
                    except Exception:
                        Z[j, i] = np.nan

            surf = ax.plot_surface(X, Y, Z, cmap="coolwarm", alpha=0.85, edgecolor="none")
            ax.set_xlabel(xvar.capitalize())
            ax.set_ylabel(yvar.capitalize())
            ax.set_zlabel("Surge")
            ax.set_title(f"{xvar.capitalize()} × {yvar.capitalize()} → Surge")
            fig.colorbar(surf, ax=ax, shrink=0.6)
    except Exception:
        pass

    fig.tight_layout()
    _save(fig, dirname, "05_control_surfaces.png")
    return fig


def plot_flc_vs_dataset(flc_sim=None, df_sample=None, dirname="flc"):
    """Scatter: FLC surge vs actual surge_multiplier from dataset."""
    if flc_sim is None:
        try:
            flc_sim = joblib.load(os.path.join(MODELS_DIR, "flc_sim.joblib"))
        except Exception:
            return None

    if df_sample is None:
        try:
            df_sample = pd.read_csv(os.path.join(DATA_DIR, "flc_data.csv")).sample(n=500, random_state=SEED)
        except Exception:
            return None

    flc_preds = []
    actual = df_sample["surge_multiplier"].values
    traffic_vals = df_sample["traffic_level_encoded"].values * 25.0 + 12.5
    weather_vals = df_sample["weather_severity"].values
    demand_vals = df_sample["demand_index"].fillna(0).values

    for i in range(len(df_sample)):
        try:
            sim2 = ctrl.ControlSystemSimulation(flc_sim.ctrl)
            sim2.input["traffic"] = min(100, max(0, traffic_vals[i]))
            sim2.input["weather"] = min(1.0, max(0.0, weather_vals[i]))
            sim2.input["demand"] = min(100, max(0, demand_vals[i]))
            sim2.compute()
            flc_preds.append(sim2.output["surge"])
        except Exception:
            flc_preds.append(np.nan)

    flc_preds = np.array(flc_preds)
    valid = ~np.isnan(flc_preds)

    fig, ax = plt.subplots(figsize=(7, 7))
    ax.scatter(actual[valid], flc_preds[valid], alpha=0.3, s=5, c="#1f77b4", edgecolors="none")
    lims = [1.0, 3.0]
    ax.plot(lims, lims, "r--", linewidth=1.2)
    ax.set_xlabel("Actual Surge Multiplier")
    ax.set_ylabel("FLC Predicted Surge")
    ax.set_title(f"FLC vs Dataset (n={valid.sum()})")
    fig.tight_layout()
    _save(fig, dirname, "05_flc_vs_dataset.png")
    return fig


# ──────────────────────────────────────────────────────────────────────
#  TASK 2B: GA Optimization Plots
# ──────────────────────────────────────────────────────────────────────

def plot_ga_convergence(ga_results=None, dirname="ga_optimization"):
    """GA convergence plot: best and average fitness per generation."""
    if ga_results is None:
        try:
            with open(os.path.join(TABLES_DIR, "ga_results.json")) as f:
                ga_results = json.load(f)
        except Exception:
            return None

    if "fitness_history" not in ga_results:
        return None

    log = ga_results["fitness_history"]
    fig, ax = plt.subplots(figsize=(10, 5))

    gens = range(len(log))
    mins = [log[i]["min"] for i in range(len(log))]
    avgs = [log[i]["avg"] for i in range(len(log))]

    ax.plot(gens, mins, "b-", linewidth=1.5, label="Best Fitness")
    ax.plot(gens, avgs, "r-", linewidth=1.0, alpha=0.7, label="Average Fitness")
    ax.axhline(ga_results["baseline_mse"], color="gray", linestyle="--", linewidth=1,
               label=f"Baseline MSE={ga_results['baseline_mse']:.4f}")
    ax.set_xlabel("Generation")
    ax.set_ylabel("MSE")
    ax.set_title("GA Convergence — FLC Membership Optimization")
    ax.legend(fontsize=9)
    ax.set_yscale("log")
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    _save(fig, dirname, "06_ga_convergence.png")
    return fig


def plot_ga_mf_comparison(ga_results=None, dirname="ga_optimization"):
    """Before/after membership function comparison for optimized FLC."""
    if ga_results is None:
        try:
            with open(os.path.join(TABLES_DIR, "ga_results.json")) as f:
                ga_results = json.load(f)
        except Exception:
            return None

    if "best_genes" not in ga_results or "default_genes" not in ga_results:
        return None

    try:
        from task2.implementation.ga_optimizer import build_flc_from_genes, GENE_DEFAULTS
        default_sim = build_flc_from_genes(GENE_DEFAULTS)
        opt_sim = build_flc_from_genes(ga_results["best_genes"])
    except Exception:
        return None

    ctrl_default = default_sim.ctrl
    ctrl_opt = opt_sim.ctrl

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    var_names = ["traffic", "weather", "demand", "surge"]
    titles = ["Traffic Level", "Weather Severity", "Demand Index", "Surge Multiplier"]

    for ax, var_name, title in zip(axes, var_names, titles):
        var_d = ctrl_default.get_var(var_name)
        var_o = ctrl_opt.get_var(var_name)
        colors_d = plt.cm.Blues(np.linspace(0.3, 0.8, len(var_d.terms)))
        colors_o = plt.cm.Reds(np.linspace(0.3, 0.8, len(var_o.terms)))

        for label, color_d in zip(var_d.terms, colors_d):
            ax.plot(var_d.universe, var_d[label].mf, "--", linewidth=1.2, color=color_d, alpha=0.7)
        for label, color_o in zip(var_o.terms, colors_o):
            ax.plot(var_o.universe, var_o[label].mf, "-", linewidth=1.2, color=color_o)
            ax.fill_between(var_o.universe, var_o[label].mf, alpha=0.1, color=color_o)

        dummy_dashed = plt.Line2D([], [], color="gray", linestyle="--", label="Original")
        dummy_solid = plt.Line2D([], [], color="gray", linestyle="-", label="Optimized")
        ax.legend(handles=[dummy_dashed, dummy_solid], fontsize=8)
        ax.set_xlabel(var_name.capitalize())
        ax.set_ylabel("Membership")
        ax.set_title(title)
        ax.set_ylim(0, 1.05)

    fig.suptitle("Before/After Membership Function Comparison", fontsize=14, y=1.02)
    fig.tight_layout()
    _save(fig, dirname, "06_ga_mf_comparison.png")
    return fig


# ──────────────────────────────────────────────────────────────────────
#  TASK 2C: CEC Benchmark Plots
# ──────────────────────────────────────────────────────────────────────

def plot_cec_convergence(experiments=None, dirname="cec_comparison"):
    """Convergence curves for all 8 CEC experiments."""
    if experiments is None:
        try:
            with open(os.path.join(TABLES_DIR, "cec_summary.json")) as f:
                experiments = json.load(f)
        except Exception:
            return None

    if not experiments:
        return None

    n = len(experiments)
    cols = 4
    rows = (n + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(16, 3.5 * rows))
    axes = np.atleast_1d(axes).flatten()

    for idx, exp in enumerate(experiments):
        ax = axes[idx]
        conv_file = exp.get("convergence_file", "")
        conv_path = os.path.join(MODELS_DIR, conv_file)

        if os.path.exists(conv_path):
            try:
                histories = joblib.load(conv_path)
                histories = np.array(histories)
                mean_curve = histories.mean(axis=0)
                std_curve = histories.std(axis=0)
                gens = range(len(mean_curve))

                ax.plot(gens, mean_curve, "b-", linewidth=1.5)
                ax.fill_between(gens, mean_curve - std_curve, mean_curve + std_curve,
                                alpha=0.2, color="blue")
            except Exception:
                pass

        ax.set_title(f"{exp['function']} D={exp['dimension']} {exp['algorithm']}", fontsize=10)
        ax.set_xlabel("Iterations" if idx >= (rows - 1) * cols else "")
        ax.set_ylabel("Fitness" if idx % cols == 0 else "")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)

    for idx in range(n, len(axes)):
        fig.delaxes(axes[idx])

    fig.suptitle("CEC 2005 Benchmark — Convergence Curves (mean ± std, 15 runs)", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, dirname, "07_convergence_curves.png")
    return fig


def plot_cec_boxplots(experiments=None, dirname="cec_comparison"):
    """Box plots: 4 panels — Sphere D=2, Sphere D=10, Rastrigin D=2, Rastrigin D=10."""
    if experiments is None:
        try:
            with open(os.path.join(TABLES_DIR, "cec_summary.json")) as f:
                experiments = json.load(f)
        except Exception:
            return None

    if not experiments:
        return None

    combos = [
        ("Sphere", 2, "Sphere — D=2"),
        ("Sphere", 10, "Sphere — D=10"),
        ("Rastrigin", 2, "Rastrigin — D=2"),
        ("Rastrigin", 10, "Rastrigin — D=10"),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    for ax, (func_name, dim, title) in zip(axes, combos):
        data = []
        for exp in experiments:
            if exp["function"] == func_name and exp["dimension"] == dim:
                conv_file = exp.get("convergence_file", "")
                conv_path = os.path.join(MODELS_DIR, conv_file)
                if os.path.exists(conv_path):
                    try:
                        histories = joblib.load(conv_path)
                        final_vals = [h[-1] for h in histories]
                        data.append((exp["algorithm"], final_vals))
                    except Exception:
                        pass

        bp_data = [d[1] for d in data]
        labels = [d[0] for d in data]
        bp = ax.boxplot(bp_data, labels=labels, patch_artist=True, widths=0.4)
        colors = ["#1f77b4", "#ff7f0e"]
        for patch, color in zip(bp["boxes"], colors[:len(bp_data)]):
            patch.set_facecolor(color)
            patch.set_alpha(0.6)
        ax.set_title(title)
        ax.set_ylabel("Best Fitness")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("CEC 2005 Benchmark — Final Fitness Distribution", fontsize=13, y=1.02)
    fig.tight_layout()
    _save(fig, dirname, "07_cec_boxplots.png")
    return fig


# ──────────────────────────────────────────────────────────────────────
#  Generate ALL plots from saved artifacts
# ──────────────────────────────────────────────────────────────────────

def generate_all_plots():
    """Generate all plots using saved predictions/artifacts from disk."""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    print("Generating all plots from saved artifacts...")
    import joblib as jl

    # ── Task 1A: GP Regression plots ──
    results_csv = os.path.join(TABLES_DIR, "reg_combined_results.csv")
    preds_path = os.path.join(MODELS_DIR, "reg_predictions.joblib")
    if os.path.exists(results_csv) and os.path.exists(preds_path):
        print("\n[GP Regression] Generating plots...")
        try:
            results_df = pd.read_csv(results_csv)
            preds = jl.load(preds_path)
            y_test = np.array(preds["y_test"])

            gp_models = results_df[results_df["Type"] == "GP"]["Model"].tolist()
            bl_models = results_df[results_df["Type"] == "Baseline"]["Model"].tolist()

            test_results = {}
            for name in gp_models:
                m = {"y_pred": np.array(preds.get(f"{name}_y_pred", np.zeros_like(y_test))),
                     "y_std": np.array(preds.get(f"{name}_y_std", np.zeros_like(y_test)))}
                m["rmse"] = np.sqrt(np.mean((y_test - m["y_pred"]) ** 2))
                test_results[name] = m

            bl_results = {}
            for name in bl_models:
                bl_results[name] = {"y_pred": np.array(preds.get(f"{name}_y_pred", np.zeros_like(y_test)))}

            plot_prediction_vs_actual(test_results, y_test)
            plot_residual_distributions(test_results, y_test)
            plot_kernel_vs_baseline(test_results, bl_results)
            plot_confidence_intervals(test_results, y_test)
            print("  GP Regression plots saved.")
        except Exception as e:
            print(f"  Skipped GP Regression plots: {e}")

    # ── Task 1B: GP Classification plots ──
    results_csv = os.path.join(TABLES_DIR, "cls_combined_results.csv")
    preds_path = os.path.join(MODELS_DIR, "cls_predictions.joblib")
    if os.path.exists(results_csv) and os.path.exists(preds_path):
        print("\n[GP Classification] Generating plots...")
        try:
            results_df = pd.read_csv(results_csv)
            preds = jl.load(preds_path)
            y_test = np.array(preds["y_test"])
            class_names = ["free_flow", "light", "moderate"]

            gp_models = results_df[results_df["Type"] == "GP"]["Model"].tolist()
            bl_models = results_df[results_df["Type"] == "Baseline"]["Model"].tolist()

            test_results = {}
            for name in gp_models:
                y_pred = np.array(preds.get(f"{name}_y_pred", np.zeros_like(y_test)))
                m = {"y_pred": y_pred}
                if f"{name}_y_prob" in preds:
                    m["y_prob"] = np.array(preds[f"{name}_y_prob"])
                cm = np.zeros((3, 3), dtype=int)
                for i in range(len(y_test)):
                    yi, yp = int(y_test[i]), int(y_pred[i])
                    cm[yi][yp] += 1
                m["confusion_matrix"] = cm.tolist()
                m["f1_per_class"] = [np.mean(y_pred[y_test == c] == c) for c in range(3)]
                test_results[name] = m

            bl_results = {}
            for name in bl_models:
                key = f"{name}_y_pred"
                if key in preds:
                    m = {"y_pred": np.array(preds[key])}
                    prob_key = f"{name}_y_prob"
                    if prob_key in preds:
                        m["y_prob"] = np.array(preds[prob_key])
                    m["f1_per_class"] = [np.mean(m["y_pred"][y_test == c] == c) for c in range(3)]
                    bl_results[name] = m

            plot_confusion_matrices(test_results, y_test, class_names)
            plot_roc_curves(test_results, y_test, class_names)
            plot_f1_comparison(test_results, bl_results, class_names)
            print("  GP Classification plots saved.")
        except Exception as e:
            print(f"  Skipped GP Classification plots: {e}")

    # ── Task 1C: BN plots ──
    try:
        from .bayesian_network import load_artifacts as load_bn
        bn_artifacts = load_bn()
        if bn_artifacts and "model" in bn_artifacts:
            print("\n[Bayesian Network] Generating plots...")
            plot_bn_dag(bn_artifacts["model"], bn_artifacts["model"].edges())
            if "queries" in bn_artifacts:
                plot_inference_queries(bn_artifacts["queries"])
            print("  BN plots saved.")
    except Exception as e:
        print(f"  Skipped BN plots: {e}")

    # ── Task 2A: FLC plots ──
    flc_sim_path = os.path.join(MODELS_DIR, "flc_sim.joblib")
    if os.path.exists(flc_sim_path):
        print("\n[FLC Surge Controller] Generating plots...")
        try:
            flc_sim = jl.load(flc_sim_path)
            plot_flc_membership_functions(flc_sim)
            plot_flc_control_surfaces(flc_sim)
            plot_flc_vs_dataset(flc_sim)
            print("  FLC plots saved.")
        except Exception as e:
            print(f"  Skipped FLC plots: {e}")

    # ── Task 2B: GA Optimization plots ──
    ga_results_path = os.path.join(TABLES_DIR, "ga_results.json")
    if os.path.exists(ga_results_path):
        print("\n[GA Optimization] Generating plots...")
        try:
            with open(ga_results_path) as f:
                ga_results = json.load(f)
            plot_ga_convergence(ga_results)
            plot_ga_mf_comparison(ga_results)
            print("  GA plots saved.")
        except Exception as e:
            print(f"  Skipped GA plots: {e}")

    # ── Task 2C: CEC Benchmark plots ──
    cec_summary_path = os.path.join(TABLES_DIR, "cec_summary.json")
    if os.path.exists(cec_summary_path):
        print("\n[CEC Benchmark] Generating plots...")
        try:
            with open(cec_summary_path) as f:
                cec_experiments = json.load(f)
            plot_cec_convergence(cec_experiments)
            plot_cec_boxplots(cec_experiments)
            print("  CEC plots saved.")
        except Exception as e:
            print(f"  Skipped CEC plots: {e}")

    print("\nAll plots generated.")


if __name__ == "__main__":
    generate_all_plots()
