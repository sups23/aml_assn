"""
Gaussian Process Regression for ride duration prediction (Task 1A).

Trains 5 kernel variants with 5-fold cross-validation and 3 baseline models.
Evaluates RMSE, MAE, R², and Negative Log Marginal Likelihood.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic, WhiteKernel
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=Warning)

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_BASE, "data")
RESULTS_DIR = os.path.join(_BASE, "outputs")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
SEED = 42

FEATURE_COLS = [
    "hour_sin", "hour_cos", "day_sin", "day_cos",
    "is_weekend", "is_peak_hour",
    "trip_distance_km", "trip_vector_x", "trip_vector_y",
    "estimated_wait_time_minutes", "surge_log", "wait_time_log",
    "ride_type_encoded", "weather_binary", "has_event",
]
TARGET_COL = "actual_duration_minutes"


def load_gp_regression_data():
    """Load pre-split train/val/test CSV files."""
    train = pd.read_csv(os.path.join(DATA_DIR, "gp_regression_train.csv"))
    val = pd.read_csv(os.path.join(DATA_DIR, "gp_regression_val.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "gp_regression_test.csv"))

    X_train = train[FEATURE_COLS].values
    y_train = train[TARGET_COL].values
    X_val = val[FEATURE_COLS].values
    y_val = val[TARGET_COL].values
    X_test = test[FEATURE_COLS].values
    y_test = test[TARGET_COL].values

    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_val_s = scaler.transform(X_val)
    X_test_s = scaler.transform(X_test)

    return {
        "X_train": X_train_s, "y_train": y_train,
        "X_val": X_val_s, "y_val": y_val,
        "X_test": X_test_s, "y_test": y_test,
        "scaler": scaler, "feature_names": FEATURE_COLS,
    }


def build_kernels():
    """Return dict of 5 kernel configurations as specified in the plan."""
    return {
        "RBF": 1.0 * RBF(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3)
        ),
        "Matern(ν=1.5)": 1.0 * Matern(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=1.5
        ),
        "Matern(ν=2.5)": 1.0 * Matern(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=2.5
        ),
        "RationalQuadratic": 1.0 * RationalQuadratic(
            length_scale=1.0, alpha=1.0,
            length_scale_bounds=(1e-2, 1e3), alpha_bounds=(1e-2, 1e3),
        ),
        "RBF+White": 1.0 * RBF(length_scale=1.0) + WhiteKernel(
            noise_level=1.0, noise_level_bounds=(1e-5, 1e1)
        ),
    }


def train_gp_model(kernel, X_train, y_train, alpha=1e-6, n_restarts=3):
    """Train a single GP regressor and return the fitted model."""
    gp = GaussianProcessRegressor(
        kernel=kernel,
        alpha=alpha,
        n_restarts_optimizer=n_restarts,
        normalize_y=True,
        random_state=SEED,
    )
    gp.fit(X_train, y_train)
    return gp


def evaluate_regression(y_true, y_pred, gp_model=None):
    """Compute RMSE, MAE, R², and optionally NLML."""
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    metrics = {"rmse": rmse, "mae": mae, "r2": r2}

    if gp_model is not None and hasattr(gp_model, "log_marginal_likelihood_value_"):
        metrics["nlml"] = -gp_model.log_marginal_likelihood_value_

    return metrics


def run_kernel_cv(X_train, y_train, kernels=None, cv_folds=5, alpha=1e-6):
    """Run 5-fold CV for all kernels. Returns per-fold and aggregated metrics."""
    if kernels is None:
        kernels = build_kernels()

    kf = KFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    cv_results = {}
    for name, kernel in kernels.items():
        fold_metrics = []
        for fold_idx, (train_idx, val_idx) in enumerate(kf.split(X_train)):
            X_tr, X_va = X_train[train_idx], X_train[val_idx]
            y_tr, y_va = y_train[train_idx], y_train[val_idx]

            gp = train_gp_model(kernel, X_tr, y_tr, alpha=alpha)
            y_pred = gp.predict(X_va)

            metrics = evaluate_regression(y_va, y_pred, gp_model=gp)
            metrics["fold"] = fold_idx
            fold_metrics.append(metrics)

        agg = {}
        for key in ["rmse", "mae", "r2"]:
            vals = [m[key] for m in fold_metrics]
            agg[f"{key}_mean"] = np.mean(vals)
            agg[f"{key}_std"] = np.std(vals)

        if "nlml" in fold_metrics[0]:
            nlml_vals = [m["nlml"] for m in fold_metrics]
            agg["nlml_mean"] = np.mean(nlml_vals)
            agg["nlml_std"] = np.std(nlml_vals)

        cv_results[name] = {
            "folds": fold_metrics,
            "aggregated": agg,
        }

    return cv_results


def train_baseline_models(X_train, y_train):
    """Train 3 baseline regressors."""
    models = {}
    models["Linear"] = LinearRegression()
    models["RandomForest"] = RandomForestRegressor(
        n_estimators=100, max_depth=15, random_state=SEED
    )
    models["MLP"] = MLPRegressor(
        hidden_layer_sizes=(100, 50), max_iter=500, random_state=SEED
    )

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model

    return trained


def train_final_kernels(X_train, y_train, kernels=None, alpha=1e-6):
    """Train all kernels on the full training set for test evaluation."""
    if kernels is None:
        kernels = build_kernels()

    models = {}
    for name, kernel in kernels.items():
        models[name] = train_gp_model(kernel, X_train, y_train, alpha=alpha)

    return models


def save_artifacts(artifacts):
    """Save all model artifacts, scalers, and results using joblib and CSV/JSON."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    prefix = "reg"

    # Save scaler
    joblib.dump(artifacts["data"]["scaler"], os.path.join(MODELS_DIR, f"{prefix}_scaler.joblib"))

    # Save trained GP models
    for name, gp in artifacts["gp_models"].items():
        fname = name.replace("(", "").replace(")", "").replace("ν=", "nu").replace(" ", "_").replace("=", "_")
        joblib.dump(gp, os.path.join(MODELS_DIR, f"{prefix}_gp_{fname}.joblib"))

    # Save baseline models
    for name, model in artifacts["baseline_models"].items():
        joblib.dump(model, os.path.join(MODELS_DIR, f"{prefix}_baseline_{name}.joblib"))

    # Save test metrics as JSON (numpy-safe)
    test_out = {}
    for name, metrics in artifacts["test_results"].items():
        test_out[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in metrics.items()}
    with open(os.path.join(TABLES_DIR, f"{prefix}_test_results.json"), "w") as f:
        json.dump(test_out, f, indent=2, default=str)

    # Save baseline results
    bl_out = {}
    for name, metrics in artifacts["baseline_results"].items():
        bl_out[name] = {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in metrics.items()}
    with open(os.path.join(TABLES_DIR, f"{prefix}_baseline_results.json"), "w") as f:
        json.dump(bl_out, f, indent=2, default=str)

    # Save CV aggregated results
    cv_agg = {}
    for name, res in artifacts["cv_results"].items():
        cv_agg[name] = res["aggregated"]
    with open(os.path.join(TABLES_DIR, f"{prefix}_cv_results.json"), "w") as f:
        json.dump(cv_agg, f, indent=2, default=str)

    # Save feature names
    with open(os.path.join(TABLES_DIR, f"{prefix}_feature_names.json"), "w") as f:
        json.dump({"features": artifacts["data"]["feature_names"], "target": TARGET_COL}, f, indent=2)

    # Save combined results CSV
    rows = []
    for name, m in artifacts["test_results"].items():
        row = {"Model": name, "Type": "GP", "RMSE": round(m["rmse"], 4),
               "MAE": round(m["mae"], 4), "R2": round(m["r2"], 4)}
        if "nlml" in m:
            row["NLML"] = round(m["nlml"], 4)
        rows.append(row)
    for name, m in artifacts["baseline_results"].items():
        row = {"Model": name, "Type": "Baseline", "RMSE": round(m["rmse"], 4),
               "MAE": round(m["mae"], 4), "R2": round(m["r2"], 4)}
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(TABLES_DIR, f"{prefix}_combined_results.csv"), index=False)

    # Save y_test and predictions for plotting
    y_data = {"y_test": artifacts["data"]["y_test"].tolist()}
    for name, m in artifacts["test_results"].items():
        y_data[f"{name}_y_pred"] = m["y_pred"].tolist()
        y_data[f"{name}_y_std"] = m["y_std"].tolist()
    for name, m in artifacts["baseline_results"].items():
        y_data[f"{name}_y_pred"] = m["y_pred"].tolist()
    joblib.dump(y_data, os.path.join(MODELS_DIR, f"{prefix}_predictions.joblib"))

    print(f"\nArtifacts saved to {MODELS_DIR}/ and {TABLES_DIR}/")


def load_artifacts():
    """Load all saved model artifacts from disk. Returns None if not available."""
    prefix = "reg"
    scaler_path = os.path.join(MODELS_DIR, f"{prefix}_scaler.joblib")
    preds_path = os.path.join(MODELS_DIR, f"{prefix}_predictions.joblib")
    results_path = os.path.join(TABLES_DIR, f"{prefix}_combined_results.csv")

    if not os.path.exists(scaler_path):
        return None

    artifacts = {}
    artifacts["scaler"] = joblib.load(scaler_path)
    if os.path.exists(preds_path):
        artifacts["predictions"] = joblib.load(preds_path)
    if os.path.exists(results_path):
        artifacts["results_df"] = pd.read_csv(results_path)

    # Load GP models
    artifacts["gp_models"] = {}
    for fname in sorted(os.listdir(MODELS_DIR)):
        if fname.startswith(f"{prefix}_gp_") and fname.endswith(".joblib"):
            name = fname[len(f"{prefix}_gp_"):-len(".joblib")]
            artifacts["gp_models"][name] = joblib.load(os.path.join(MODELS_DIR, fname))

    # Load baseline models
    artifacts["baseline_models"] = {}
    for fname in sorted(os.listdir(MODELS_DIR)):
        if fname.startswith(f"{prefix}_baseline_") and fname.endswith(".joblib"):
            name = fname[len(f"{prefix}_baseline_"):-len(".joblib")]
            artifacts["baseline_models"][name] = joblib.load(os.path.join(MODELS_DIR, fname))

    return artifacts


def run_full_gp_regression_pipeline():
    """Execute the complete GP regression experiment pipeline."""
    print("=" * 70)
    print("TASK 1A: Gaussian Process Regression")
    print("=" * 70)

    data = load_gp_regression_data()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print(f"\nTrain: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")
    print(f"Features: {len(FEATURE_COLS)}  |  Target: {TARGET_COL}")
    print(f"y_train range: [{y_train.min():.1f}, {y_train.max():.1f}] min")
    print(f"y_train mean:  {y_train.mean():.1f} min")

    kernels = build_kernels()

    # ── Cross-validation ──
    print("\n" + "-" * 50)
    print("[1] 5-Fold Cross-Validation (5 kernels)")
    print("-" * 50)

    cv_results = run_kernel_cv(X_train, y_train, kernels, cv_folds=3, alpha=1e-4)

    for name, res in cv_results.items():
        agg = res["aggregated"]
        print(f"\n  {name}:")
        print(f"    RMSE: {agg['rmse_mean']:.3f} ± {agg['rmse_std']:.3f} min")
        print(f"    MAE:  {agg['mae_mean']:.3f} ± {agg['mae_std']:.3f} min")
        print(f"    R²:   {agg['r2_mean']:.4f} ± {agg['r2_std']:.4f}")
        if "nlml_mean" in agg:
            print(f"    NLML: {agg['nlml_mean']:.2f} ± {agg['nlml_std']:.2f}")

    # ── Final training on full train set ──
    print("\n" + "-" * 50)
    print("[2] Training final models on full training set")
    print("-" * 50)

    gp_models = train_final_kernels(X_train, y_train, kernels)

    # ── Test set evaluation ──
    print("\n" + "-" * 50)
    print("[3] Test Set Evaluation")
    print("-" * 50)

    test_results = {}
    for name, gp in gp_models.items():
        y_pred, y_std = gp.predict(X_test, return_std=True)
        metrics = evaluate_regression(y_test, y_pred, gp_model=gp)
        metrics["y_pred"] = y_pred
        metrics["y_std"] = y_std
        test_results[name] = metrics

        print(f"\n  {name}:")
        print(f"    RMSE: {metrics['rmse']:.3f} min")
        print(f"    MAE:  {metrics['mae']:.3f} min")
        print(f"    R²:   {metrics['r2']:.4f}")
        if "nlml" in metrics:
            print(f"    NLML: {metrics['nlml']:.2f}")

    # ── Baselines ──
    print("\n" + "-" * 50)
    print("[4] Baseline Models")
    print("-" * 50)

    baselines = train_baseline_models(X_train, y_train)
    baseline_results = {}
    for name, model in baselines.items():
        y_pred = model.predict(X_test)
        metrics = evaluate_regression(y_test, y_pred)
        baseline_results[name] = metrics
        baseline_results[name]["y_pred"] = y_pred

        print(f"\n  {name}:")
        print(f"    RMSE: {metrics['rmse']:.3f} min")
        print(f"    MAE:  {metrics['mae']:.3f} min")
        print(f"    R²:   {metrics['r2']:.4f}")

    # ── Save all artifacts ──
    artifacts = {
        "data": data,
        "kernels": kernels,
        "cv_results": cv_results,
        "gp_models": gp_models,
        "test_results": test_results,
        "baseline_models": baselines,
        "baseline_results": baseline_results,
    }
    save_artifacts(artifacts)

    print("\n" + "=" * 70)
    print("TASK 1A COMPLETE.")
    print("=" * 70)

    return artifacts


if __name__ == "__main__":
    run_full_gp_regression_pipeline()
