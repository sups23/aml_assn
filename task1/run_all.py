#!/usr/bin/env python
"""
Unified runner script for Task 1: Ride-sharing ML pipeline.

Usage:
    python run_all.py              # Run all phases
    python run_all.py --phase 1    # Phase 1: Preprocessing
    python run_all.py --phase 2    # Phase 2: GP Regression (Task 1A)
    python run_all.py --phase 3    # Phase 3: GP Classification (Task 1B)
    python run_all.py --phase 4    # Phase 4: Bayesian Network (Task 1C)
    python run_all.py --plots-only # Generate plots from saved models
"""

import os
import sys
import argparse
import time
import joblib

_BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(_BASE)

OUTPUTS_DIR = os.path.join(_BASE, "outputs")
MODELS_DIR  = os.path.join(OUTPUTS_DIR, "models")
TABLES_DIR  = os.path.join(OUTPUTS_DIR, "tables")
PLOTS_DIR   = os.path.join(OUTPUTS_DIR, "plots")


def ensure_dirs():
    """Create all required output directories."""
    for d in [OUTPUTS_DIR, MODELS_DIR, TABLES_DIR]:
        os.makedirs(d, exist_ok=True)
    for sub in ["eda", "gp_regression", "gp_classification", "bayesian_network"]:
        os.makedirs(os.path.join(PLOTS_DIR, sub), exist_ok=True)


def run_phase1():
    """Phase 1: Data Preparation & Exploration."""
    print("\n" + "#" * 70)
    print("# PHASE 1: Data Preparation & Exploration")
    print("#" * 70)
    from implementation.preprocessing import run_full_pipeline
    artifacts = run_full_pipeline()

    out_path = os.path.join(MODELS_DIR, "preprocessing_artifacts.joblib")
    saveable = {}
    for key in ["reg_splits", "cls_splits", "eda", "gp_reg_features",
                "gp_cls_features", "reg_target", "bn_columns"]:
        if key in artifacts:
            value = artifacts[key]
            if key in ("reg_splits", "cls_splits"):
                saveable[key] = {k: v for k, v in value.items()
                                 if isinstance(k, str) and not k.endswith(("_X", "_y"))}
            else:
                saveable[key] = value
    joblib.dump(saveable, out_path)
    print(f"Preprocessing artifacts saved to {out_path}")
    return artifacts


def run_phase2():
    """Phase 2: GP Regression (Task 1A)."""
    print("\n" + "#" * 70)
    print("# PHASE 2: Task 1A — Gaussian Process Regression")
    print("#" * 70)
    from implementation.gp_regression import run_full_gp_regression_pipeline

    scaler_path = os.path.join(MODELS_DIR, "reg_scaler.joblib")
    if os.path.exists(scaler_path):
        print("\nExisting models found. Loading from disk...")
        from implementation.gp_regression import load_artifacts
        artifacts = load_artifacts()
        if artifacts and artifacts.get("gp_models"):
            n_gp = len(artifacts["gp_models"])
            n_bl = len(artifacts.get("baseline_models", {}))
            print(f"Loaded {n_gp} GP models and {n_bl} baselines from disk.")
            return artifacts

    print("\nNo saved models found. Training from scratch...")
    return run_full_gp_regression_pipeline()


def run_phase3():
    """Phase 3: GP Classification (Task 1B)."""
    print("\n" + "#" * 70)
    print("# PHASE 3: Task 1B — Gaussian Process Classification")
    print("#" * 70)
    from implementation.gp_classification import run_full_gp_classification_pipeline

    scaler_path = os.path.join(MODELS_DIR, "cls_scaler.joblib")
    if os.path.exists(scaler_path):
        print("\nExisting models found. Loading from disk...")
        from implementation.gp_classification import load_artifacts
        artifacts = load_artifacts()
        if artifacts and artifacts.get("gp_models"):
            n_gp = len(artifacts["gp_models"])
            n_bl = len(artifacts.get("baseline_models", {}))
            print(f"Loaded {n_gp} GP models and {n_bl} baselines from disk.")
            return artifacts

    print("\nNo saved models found. Training from scratch...")
    return run_full_gp_classification_pipeline()


def run_phase4():
    """Phase 4: Bayesian Network (Task 1C)."""
    print("\n" + "#" * 70)
    print("# PHASE 4: Task 1C — Bayesian Network")
    print("#" * 70)
    from implementation.bayesian_network import run_full_bn_pipeline

    bn_path = os.path.join(MODELS_DIR, "bn_model.joblib")
    if os.path.exists(bn_path):
        print("\nExisting model found. Loading from disk...")
        from implementation.bayesian_network import load_artifacts
        artifacts = load_artifacts()
        if artifacts and artifacts.get("model"):
            print("BN model loaded from disk.")
            return artifacts

    print("\nNo saved model found. Training from scratch...")
    return run_full_bn_pipeline()


def generate_plots():
    """Generate all plots from saved artifacts."""
    print("\n" + "#" * 70)
    print("# Generating Plots")
    print("#" * 70)
    try:
        from implementation.visualization import generate_all_plots
        generate_all_plots()
    except ImportError as e:
        print(f"Could not import plot generator: {e}")


def print_summary():
    """Print a summary of what was saved."""
    print("\n" + "=" * 70)
    print("PIPELINE SUMMARY")
    print("=" * 70)
    print(f"\nOutput directory: {OUTPUTS_DIR}")

    if os.path.exists(MODELS_DIR):
        model_files = sorted(os.listdir(MODELS_DIR))
        print(f"\nSaved models ({len(model_files)}):")
        for f in model_files[:10]:
            size_kb = os.path.getsize(os.path.join(MODELS_DIR, f)) / 1024
            print(f"  {f} ({size_kb:.0f} KB)")
        if len(model_files) > 10:
            print(f"  ... and {len(model_files) - 10} more")

    if os.path.exists(PLOTS_DIR):
        for sub in sorted(os.listdir(PLOTS_DIR)):
            subpath = os.path.join(PLOTS_DIR, sub)
            if os.path.isdir(subpath):
                pngs = [f for f in os.listdir(subpath) if f.endswith(".png")]
                if pngs:
                    print(f"  {sub}/ — {len(pngs)} plot(s)")

    print("\n" + "=" * 70)


def main():
    parser = argparse.ArgumentParser(description="Task 1: Ride-sharing ML pipeline")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3, 4],
                        help="1=Preprocess, 2=GPreg, 3=GPcls, 4=BN")
    parser.add_argument("--plots-only", action="store_true",
                        help="Only generate plots from existing saved data")
    args = parser.parse_args()

    ensure_dirs()
    start_time = time.time()

    if args.plots_only:
        generate_plots()
        print_summary()
        return

    phase_map = {1: run_phase1, 2: run_phase2, 3: run_phase3, 4: run_phase4}

    if args.phase:
        if args.phase in phase_map:
            phase_map[args.phase]()
        generate_plots()
    else:
        run_phase1()
        run_phase2()
        run_phase3()
        run_phase4()
        generate_plots()

    elapsed = time.time() - start_time
    print(f"\nTotal elapsed time: {elapsed/60:.1f} minutes")
    print_summary()


if __name__ == "__main__":
    main()
