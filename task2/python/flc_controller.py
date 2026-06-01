"""
Fuzzy Logic Controller for Ride Surge Pricing (Task 2A).

Mamdani FIS with 3 inputs (traffic, weather severity, demand) and 1 output (surge multiplier).
Uses scikit-fuzzy for membership functions, rules, and centroid defuzzification.
"""

import os
import json
import numpy as np
import pandas as pd
import joblib
import skfuzzy as fuzz
from skfuzzy import control as ctrl

_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATASETS_DIR = os.path.join(_BASE, "datasets")
RESULTS_DIR = os.path.join(_BASE, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
SEED = 42


def load_flc_data():
    """Load FLC demand data with weather severity and demand index."""
    df = pd.read_csv(os.path.join(DATASETS_DIR, "flc_data.csv"))
    return df


def build_flc():
    """Build the Mamdani FIS for surge pricing. Returns the ControlSystem and Simulation."""
    # ── Antecedents ──
    traffic = ctrl.Antecedent(np.arange(0, 101, 1), "traffic")
    weather = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "weather")
    demand = ctrl.Antecedent(np.arange(0, 101, 1), "demand")

    # ── Consequent ──
    surge = ctrl.Consequent(np.arange(1.0, 3.01, 0.01), "surge")

    # ── Traffic Membership Functions ──
    traffic["VeryLight"] = fuzz.trimf(traffic.universe, [0, 0, 20])
    traffic["Light"] = fuzz.trimf(traffic.universe, [10, 25, 40])
    traffic["Moderate"] = fuzz.trimf(traffic.universe, [30, 50, 70])
    traffic["Heavy"] = fuzz.trimf(traffic.universe, [60, 75, 90])
    traffic["Gridlock"] = fuzz.trimf(traffic.universe, [80, 100, 100])

    # ── Weather Severity Membership Functions ──
    weather["Clear"] = fuzz.trapmf(weather.universe, [0.0, 0.0, 0.2, 0.35])
    weather["Mixed"] = fuzz.trimf(weather.universe, [0.2, 0.45, 0.65])
    weather["Severe"] = fuzz.trapmf(weather.universe, [0.5, 0.75, 1.0, 1.0])

    # ── Demand Membership Functions ──
    demand["Low"] = fuzz.trimf(demand.universe, [0, 0, 40])
    demand["Medium"] = fuzz.trimf(demand.universe, [20, 50, 80])
    demand["High"] = fuzz.trimf(demand.universe, [60, 100, 100])

    # ── Surge Output Membership Functions ──
    surge["Normal"] = fuzz.trapmf(surge.universe, [0.8, 1.0, 1.2, 1.35])
    surge["Moderate"] = fuzz.trimf(surge.universe, [1.1, 1.5, 1.85])
    surge["High"] = fuzz.trimf(surge.universe, [1.6, 2.0, 2.45])
    surge["Critical"] = fuzz.trapmf(surge.universe, [2.2, 2.7, 3.0, 3.0])

    # ── Rule Base (20 rules) ──
    rules = [
        ctrl.Rule(traffic["VeryLight"] & weather["Clear"] & demand["Low"], surge["Normal"]),
        ctrl.Rule(traffic["VeryLight"] & weather["Clear"] & demand["Medium"], surge["Normal"]),
        ctrl.Rule(traffic["VeryLight"] & weather["Clear"] & demand["High"], surge["Moderate"]),
        ctrl.Rule(traffic["VeryLight"] & weather["Mixed"] & demand["Low"], surge["Normal"]),
        ctrl.Rule(traffic["VeryLight"] & weather["Mixed"] & demand["Medium"], surge["Moderate"]),
        ctrl.Rule(traffic["VeryLight"] & weather["Mixed"] & demand["High"], surge["Moderate"]),
        ctrl.Rule(traffic["Light"] & weather["Clear"] & demand["Low"], surge["Normal"]),
        ctrl.Rule(traffic["Light"] & weather["Clear"] & demand["High"], surge["Moderate"]),
        ctrl.Rule(traffic["Light"] & weather["Severe"] & demand["High"], surge["High"]),
        ctrl.Rule(traffic["Moderate"] & weather["Clear"] & demand["Low"], surge["Moderate"]),
        ctrl.Rule(traffic["Moderate"] & weather["Clear"] & demand["Medium"], surge["Moderate"]),
        ctrl.Rule(traffic["Moderate"] & weather["Clear"] & demand["High"], surge["High"]),
        ctrl.Rule(traffic["Moderate"] & weather["Mixed"] & demand["High"], surge["High"]),
        ctrl.Rule(traffic["Moderate"] & weather["Severe"] & demand["Medium"], surge["High"]),
        ctrl.Rule(traffic["Moderate"] & weather["Severe"] & demand["High"], surge["Critical"]),
        ctrl.Rule(traffic["Heavy"] & weather["Clear"] & demand["Medium"], surge["High"]),
        ctrl.Rule(traffic["Heavy"] & weather["Clear"] & demand["High"], surge["Critical"]),
        ctrl.Rule(traffic["Heavy"] & weather["Mixed"] & demand["High"], surge["Critical"]),
        ctrl.Rule(traffic["Heavy"] & weather["Severe"] & demand["Medium"], surge["Critical"]),
        ctrl.Rule(traffic["Gridlock"] & demand["High"], surge["Critical"]),
    ]

    ctrl_sys = ctrl.ControlSystem(rules)
    sim = ctrl.ControlSystemSimulation(ctrl_sys)
    return ctrl_sys, sim, traffic, weather, demand, surge


def compute_flc_surge(sim, traffic_val, weather_val, demand_val):
    """Compute FLC surge multiplier for given inputs."""
    sim.input["traffic"] = traffic_val
    sim.input["weather"] = weather_val
    sim.input["demand"] = demand_val
    try:
        sim.compute()
        return sim.output["surge"]
    except Exception:
        return np.nan


def derive_traffic_index(df):
    """Derive traffic index [0,100] from traffic_level and ride_status density."""
    traffic = df.groupby("traffic_level").size()
    idx = 0.0
    if not traffic.empty:
        idx = (df["traffic_level_encoded"].mean() / 2.0) * 100
    return df["traffic_level_encoded"].values * 25.0 + 12.5


def evaluate_flc_mse(flc_sim, df):
    """Compute MSE between FLC surge and actual surge_multiplier."""
    traffic_vals = derive_traffic_index(df)
    weather_vals = df["weather_severity"].values
    demand_vals = df["demand_index"].fillna(0).values
    actual = df["surge_multiplier"].values

    preds = []
    for i in range(len(df)):
        p = compute_flc_surge(flc_sim, min(100, max(0, traffic_vals[i])),
                              min(1.0, max(0.0, weather_vals[i])),
                              min(100, max(0, demand_vals[i])))
        preds.append(p)

    preds = np.array(preds)
    valid = ~np.isnan(preds)
    if valid.sum() == 0:
        return float("inf"), np.array([])

    mse = np.mean((preds[valid] - actual[valid]) ** 2)
    return mse, preds


def save_artifacts(artifacts):
    """Save FLC artifacts."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    prefix = "flc"

    joblib.dump(artifacts["flc_sim"], os.path.join(MODELS_DIR, f"{prefix}_sim.joblib"))
    joblib.dump(artifacts["ctrl_sys"], os.path.join(MODELS_DIR, f"{prefix}_system.joblib"))

    if hasattr(artifacts.get("mse"), "__float__"):
        mse_val = float(artifacts["mse"])
    else:
        mse_val = artifacts.get("mse", None)

    metrics = {"baseline_mse": mse_val}
    with open(os.path.join(TABLES_DIR, f"{prefix}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print(f"\nFLC artifacts saved to {MODELS_DIR}/ and {TABLES_DIR}/")


def load_artifacts():
    """Load saved FLC artifacts."""
    sim_path = os.path.join(MODELS_DIR, "flc_sim.joblib")
    if not os.path.exists(sim_path):
        return None
    artifacts = {}
    artifacts["flc_sim"] = joblib.load(sim_path)
    ctrl_path = os.path.join(MODELS_DIR, "flc_system.joblib")
    if os.path.exists(ctrl_path):
        artifacts["ctrl_sys"] = joblib.load(ctrl_path)
    return artifacts


def run_full_flc_pipeline():
    """Execute the complete FLC pipeline."""
    print("=" * 70)
    print("TASK 2A: Fuzzy Logic Controller — Ride Surge Pricing")
    print("=" * 70)

    # ── Load data ──
    print("\n[1] Loading FLC data...")
    df = load_flc_data()
    print(f"  Loaded {len(df):,} rows")

    # ── Build FLC ──
    print("\n[2] Building Mamdani FIS with 3 inputs, 1 output, 20 rules...")
    ctrl_sys, flc_sim, traffic, weather, demand, surge = build_flc()
    print(f"  Inputs: traffic [0-100], weather [0-1], demand [0-100]")
    print(f"  Output: surge [1.0-3.0]")
    print(f"  Rules: 20")

    # ── Test single inference ──
    print("\n[3] Test inference...")
    test_cases = [
        (10, 0.0, 10, "VeryLow traffic, clear, low demand"),
        (25, 0.3, 50, "Light traffic, mixed weather, medium demand"),
        (55, 0.5, 70, "Moderate traffic, severe weather, med-high demand"),
        (80, 0.8, 90, "Gridlock traffic, severe weather, high demand"),
    ]
    for t_val, w_val, d_val, desc in test_cases:
        s = compute_flc_surge(flc_sim, t_val, w_val, d_val)
        print(f"  {desc}: surge={s:.3f}")

    # ── MSE evaluation against dataset ──
    print("\n[4] Evaluating FLC against dataset surge_multiplier...")
    subsample = df.sample(n=min(2000, len(df)), random_state=SEED)
    mse, predictions = evaluate_flc_mse(flc_sim, subsample)
    print(f"  MSE vs dataset (n={len(subsample):,}): {mse:.4f}")

    valid_preds = predictions[~np.isnan(predictions)]
    if len(valid_preds) > 0:
        print(f"  FLC surge range: [{valid_preds.min():.3f}, {valid_preds.max():.3f}]")
        actual = subsample["surge_multiplier"].values[:len(valid_preds)]
        print(f"  Actual surge range: [{actual.min():.3f}, {actual.max():.3f}]")
        mae = np.mean(np.abs(valid_preds - actual[:len(valid_preds)]))
        print(f"  MAE: {mae:.4f}")

    # ── Save ──
    artifacts = {"ctrl_sys": ctrl_sys, "flc_sim": flc_sim, "mse": mse}
    save_artifacts(artifacts)

    print("\n" + "=" * 70)
    print("TASK 2A COMPLETE.")
    print("=" * 70)

    return artifacts


if __name__ == "__main__":
    run_full_flc_pipeline()
