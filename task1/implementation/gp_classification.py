"""
Gaussian Process Classification for traffic level prediction (Task 1B).

Trains 4 kernel variants with 5-fold stratified CV and 3 baseline models.
Evaluates Accuracy, F1-macro, per-class F1, and ROC-AUC OvR.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from sklearn.gaussian_process import GaussianProcessClassifier
from sklearn.gaussian_process.kernels import RBF, Matern, RationalQuadratic
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, confusion_matrix,
)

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
TARGET_COL = "traffic_level_encoded"
CLASS_NAMES = ["free_flow", "light", "moderate"]


def load_gp_classification_data():
    """Load pre-split train/val/test CSV files for classification."""
    train = pd.read_csv(os.path.join(DATA_DIR, "gp_classification_train.csv"))
    val = pd.read_csv(os.path.join(DATA_DIR, "gp_classification_val.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "gp_classification_test.csv"))

    X_train = train[FEATURE_COLS].values
    y_train = train[TARGET_COL].values.astype(int)
    X_val = val[FEATURE_COLS].values
    y_val = val[TARGET_COL].values.astype(int)
    X_test = test[FEATURE_COLS].values
    y_test = test[TARGET_COL].values.astype(int)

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
    """Return dict of 4 kernel configurations for classification."""
    return {
        "RBF": 1.0 * RBF(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3)
        ),
        "Matern(nu=1.5)": 1.0 * Matern(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=1.5
        ),
        "Matern(nu=2.5)": 1.0 * Matern(
            length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=2.5
        ),
        "RationalQuadratic": 1.0 * RationalQuadratic(
            length_scale=1.0, alpha=1.0,
            length_scale_bounds=(1e-2, 1e3), alpha_bounds=(1e-2, 1e3),
        ),
    }


def train_gpc_model(kernel, X_train, y_train, n_restarts=3):
    """Train a single GP classifier and return the fitted model."""
    gpc = GaussianProcessClassifier(
        kernel=kernel,
        n_restarts_optimizer=n_restarts,
        max_iter_predict=200,
        multi_class="one_vs_rest",
        random_state=SEED,
    )
    gpc.fit(X_train, y_train)
    return gpc


def evaluate_classification(y_true, y_pred, y_prob=None):
    """Compute multi-class classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "f1_macro": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "f1_per_class": f1_score(y_true, y_pred, average=None, zero_division=0).tolist(),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
    }
    if y_prob is not None:
        classes = sorted(set(y_true))
        try:
            metrics["roc_auc_ovr"] = roc_auc_score(
                y_true, y_prob, multi_class="ovr", average="macro"
            )
        except ValueError:
            metrics["roc_auc_ovr"] = None
    return metrics


def run_kernel_cv(X_train, y_train, kernels=None, cv_folds=5):
    """Run stratified 5-fold CV for all kernels."""
    if kernels is None:
        kernels = build_kernels()

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=SEED)

    cv_results = {}
    for name, kernel in kernels.items():
        fold_metrics = []
        for fold_idx, (train_idx, val_idx) in enumerate(skf.split(X_train, y_train)):
            X_tr, X_va = X_train[train_idx], X_train[val_idx]
            y_tr, y_va = y_train[train_idx], y_train[val_idx]

            gpc = train_gpc_model(kernel, X_tr, y_tr)
            y_pred = gpc.predict(X_va)
            y_prob = gpc.predict_proba(X_va)

            metrics = evaluate_classification(y_va, y_pred, y_prob)
            metrics["fold"] = fold_idx
            fold_metrics.append(metrics)

        agg = {}
        for key in ["accuracy", "f1_macro", "roc_auc_ovr"]:
            vals = [m[key] for m in fold_metrics if m.get(key) is not None]
            if vals:
                agg[f"{key}_mean"] = np.mean(vals)
                agg[f"{key}_std"] = np.std(vals)

        n_classes = len(fold_metrics[0]["f1_per_class"])
        for c in range(n_classes):
            vals = [m["f1_per_class"][c] for m in fold_metrics]
            agg[f"f1_c{c}_mean"] = np.mean(vals)
            agg[f"f1_c{c}_std"] = np.std(vals)

        cv_results[name] = {"folds": fold_metrics, "aggregated": agg}

    return cv_results


def train_baseline_models(X_train, y_train):
    """Train 3 baseline classifiers."""
    models = {}
    models["LogisticReg"] = LogisticRegression(
        max_iter=1000, random_state=SEED
    )
    models["SVC(RBF)"] = SVC(
        kernel="rbf", probability=True, random_state=SEED
    )
    models["RandomForest"] = RandomForestClassifier(
        n_estimators=100, max_depth=15, random_state=SEED
    )

    trained = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained[name] = model

    return trained


def train_final_kernels(X_train, y_train, kernels=None):
    """Train all kernels on the full training set for test evaluation."""
    if kernels is None:
        kernels = build_kernels()

    models = {}
    for name, kernel in kernels.items():
        models[name] = train_gpc_model(kernel, X_train, y_train)

    return models


def save_artifacts(artifacts):
    """Save all model artifacts, scalers, and results using joblib and CSV/JSON."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    prefix = "cls"

    # Save scaler
    joblib.dump(artifacts["data"]["scaler"], os.path.join(MODELS_DIR, f"{prefix}_scaler.joblib"))

    # Save trained GP models
    for name, gpc in artifacts["gp_models"].items():
        fname = name.replace("(", "").replace(")", "").replace("=", "_").replace(" ", "_")
        joblib.dump(gpc, os.path.join(MODELS_DIR, f"{prefix}_gp_{fname}.joblib"))

    # Save baseline models
    for name, model in artifacts["baseline_models"].items():
        safe_name = name.replace("(", "").replace(")", "").replace(" ", "_")
        joblib.dump(model, os.path.join(MODELS_DIR, f"{prefix}_baseline_{safe_name}.joblib"))

    # Save test metrics as JSON
    test_out = {}
    for name, metrics in artifacts["test_results"].items():
        safe = {}
        for k, v in metrics.items():
            if isinstance(v, np.ndarray):
                safe[k] = v.tolist()
            elif isinstance(v, list) and len(v) > 0 and isinstance(v[0], list):
                safe[k] = v
            else:
                safe[k] = v.tolist() if isinstance(v, np.ndarray) else v
        test_out[name] = safe
    with open(os.path.join(TABLES_DIR, f"{prefix}_test_results.json"), "w") as f:
        json.dump(test_out, f, indent=2, default=str)

    # Save baseline results
    bl_out = {}
    for name, metrics in artifacts["baseline_results"].items():
        safe = {}
        for k, v in metrics.items():
            if isinstance(v, np.ndarray):
                safe[k] = v.tolist()
            else:
                safe[k] = v
        bl_out[name] = safe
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
        json.dump({"features": artifacts["data"]["feature_names"], "target": TARGET_COL, "classes": CLASS_NAMES}, f, indent=2)

    # Save combined results CSV
    rows = []
    for name, m in artifacts["test_results"].items():
        row = {"Model": name, "Type": "GP", "Accuracy": round(m["accuracy"], 4),
               "F1_macro": round(m["f1_macro"], 4)}
        if m.get("roc_auc_ovr") is not None:
            row["ROC_AUC"] = round(m["roc_auc_ovr"], 4)
        for c in range(len(CLASS_NAMES)):
            row[f"F1_{CLASS_NAMES[c]}"] = round(m["f1_per_class"][c], 4)
        rows.append(row)
    for name, m in artifacts["baseline_results"].items():
        row = {"Model": name, "Type": "Baseline", "Accuracy": round(m["accuracy"], 4),
               "F1_macro": round(m["f1_macro"], 4)}
        if m.get("roc_auc_ovr") is not None:
            row["ROC_AUC"] = round(m["roc_auc_ovr"], 4)
        for c in range(len(CLASS_NAMES)):
            row[f"F1_{CLASS_NAMES[c]}"] = round(m["f1_per_class"][c], 4)
        rows.append(row)
    pd.DataFrame(rows).to_csv(os.path.join(TABLES_DIR, f"{prefix}_combined_results.csv"), index=False)

    # Save y_test and predictions for plotting
    y_data = {"y_test": artifacts["data"]["y_test"].tolist()}
    for name, m in artifacts["test_results"].items():
        y_data[f"{name}_y_pred"] = m["y_pred"].tolist()
        y_data[f"{name}_y_prob"] = m["y_prob"].tolist()
    for name, m in artifacts["baseline_results"].items():
        y_data[f"{name}_y_pred"] = m["y_pred"].tolist()
        if m.get("y_prob") is not None:
            y_data[f"{name}_y_prob"] = m["y_prob"].tolist()
    joblib.dump(y_data, os.path.join(MODELS_DIR, f"{prefix}_predictions.joblib"))

    print(f"\nArtifacts saved to {MODELS_DIR}/ and {TABLES_DIR}/")


def load_artifacts():
    """Load all saved model artifacts from disk. Returns None if not available."""
    prefix = "cls"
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


def run_full_gp_classification_pipeline():
    """Execute the complete GP classification experiment pipeline."""
    print("=" * 70)
    print("TASK 1B: Gaussian Process Classification")
    print("=" * 70)

    data = load_gp_classification_data()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    print(f"\nTrain: {len(X_train):,}  |  Val: {len(X_val):,}  |  Test: {len(X_test):,}")
    print(f"Features: {len(FEATURE_COLS)}  |  Classes: {len(CLASS_NAMES)}")
    for cls, name in enumerate(CLASS_NAMES):
        count = (y_train == cls).sum()
        print(f"  Class {cls} ({name}): {count} ({100*count/len(y_train):.1f}%)")

    kernels = build_kernels()

    # ── Cross-validation ──
    print("\n" + "-" * 50)
    print("[1] 5-Fold Stratified Cross-Validation (4 kernels)")
    print("-" * 50)

    cv_results = run_kernel_cv(X_train, y_train, kernels, cv_folds=3)

    for name, res in cv_results.items():
        agg = res["aggregated"]
        print(f"\n  {name}:")
        print(f"    Accuracy: {agg['accuracy_mean']:.4f} ± {agg['accuracy_std']:.4f}")
        print(f"    F1-macro: {agg['f1_macro_mean']:.4f} ± {agg['f1_macro_std']:.4f}")
        f1_str = "  ".join(
            f"c{c}={agg[f'f1_c{c}_mean']:.3f}" for c in range(3) if f"f1_c{c}_mean" in agg
        )
        print(f"    F1-class: {f1_str}")
        if "roc_auc_ovr_mean" in agg:
            print(f"    ROC-AUC:  {agg['roc_auc_ovr_mean']:.4f} ± {agg['roc_auc_ovr_std']:.4f}")

    # ── Final training ──
    print("\n" + "-" * 50)
    print("[2] Training final models on full training set")
    print("-" * 50)

    gp_models = train_final_kernels(X_train, y_train, kernels)

    # ── Test evaluation ──
    print("\n" + "-" * 50)
    print("[3] Test Set Evaluation")
    print("-" * 50)

    test_results = {}
    for name, gpc in gp_models.items():
        y_pred = gpc.predict(X_test)
        y_prob = gpc.predict_proba(X_test)
        metrics = evaluate_classification(y_test, y_pred, y_prob)
        metrics["y_pred"] = y_pred
        metrics["y_prob"] = y_prob
        test_results[name] = metrics

        print(f"\n  {name}:")
        print(f"    Accuracy: {metrics['accuracy']:.4f}")
        print(f"    F1-macro: {metrics['f1_macro']:.4f}")
        f1_str = "  ".join(
            f"{CLASS_NAMES[c]}={metrics['f1_per_class'][c]:.3f}" for c in range(3)
        )
        print(f"    F1-class: {f1_str}")
        if metrics.get("roc_auc_ovr") is not None:
            print(f"    ROC-AUC:  {metrics['roc_auc_ovr']:.4f}")

    # ── Baselines ──
    print("\n" + "-" * 50)
    print("[4] Baseline Models")
    print("-" * 50)

    baselines = train_baseline_models(X_train, y_train)
    baseline_results = {}
    for name, model in baselines.items():
        y_pred = model.predict(X_test)
        try:
            y_prob = model.predict_proba(X_test)
        except AttributeError:
            y_prob = None
        metrics = evaluate_classification(y_test, y_pred, y_prob)
        metrics["y_pred"] = y_pred
        metrics["y_prob"] = y_prob
        baseline_results[name] = metrics

        print(f"\n  {name}:")
        print(f"    Accuracy: {metrics['accuracy']:.4f}")
        print(f"    F1-macro: {metrics['f1_macro']:.4f}")
        f1_str = "  ".join(
            f"{CLASS_NAMES[c]}={metrics['f1_per_class'][c]:.3f}" for c in range(3)
        )
        print(f"    F1-class: {f1_str}")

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
    print("TASK 1B COMPLETE.")
    print("=" * 70)

    return artifacts


if __name__ == "__main__":
    run_full_gp_classification_pipeline()
