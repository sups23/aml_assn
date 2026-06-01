"""
Genetic Algorithm Optimization of FLC Membership Functions (Task 2B).

Uses DEAP to optimize ~30 real-valued genes encoding MF boundary points.
Fitness: MSE between FLC surge output and actual surge_multiplier.
"""

import os
import json
import random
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

random.seed(SEED)
np.random.seed(SEED)

try:
    from deap import base, creator, tools, algorithms
except ImportError:
    import deap.base as base
    import deap.creator as creator
    import deap.tools as tools
    import deap.algorithms as algorithms

# ── Gene definitions (boundary points to optimize) ──
# Each gene: (name, default_value, low_bound, high_bound)
GENE_DEFS = [
    ("traffic_light_high", 40, 30, 50),       # 0
    ("traffic_moderate_low", 30, 20, 40),     # 1
    ("traffic_moderate_high", 70, 60, 80),    # 2
    ("traffic_heavy_low", 60, 50, 70),        # 3
    ("traffic_heavy_high", 90, 80, 100),      # 4
    ("traffic_gridlock_low", 80, 70, 90),     # 5
    ("weather_clear_high", 0.35, 0.25, 0.45), # 6
    ("weather_severe_low", 0.50, 0.40, 0.60), # 7
    ("weather_severe_high", 1.0, 0.85, 1.0),  # 8
    ("demand_low_high", 40, 30, 50),          # 9
    ("demand_medium_high", 80, 70, 90),       # 10
    ("demand_high_low", 60, 50, 70),          # 11
    ("demand_high_high", 100, 95, 100),       # 12
    ("surge_normal_high", 1.35, 1.20, 1.50),  # 13
    ("surge_moderate_low", 1.10, 0.95, 1.25), # 14
    ("surge_moderate_high", 1.85, 1.70, 2.00),# 15
    ("surge_high_low", 1.60, 1.40, 1.75),     # 16
    ("surge_high_high", 2.45, 2.20, 2.60),    # 17
    ("surge_critical_low", 2.20, 2.00, 2.40), # 18
    ("surge_critical_mid", 2.70, 2.55, 2.85), # 19
    ("surge_critical_max", 3.0, 2.85, 3.0),   # 20
    ("traffic_light_low", 10, 5, 20),         # 21
    ("traffic_moderate_peak", 50, 40, 60),    # 22
    ("traffic_heavy_peak", 75, 65, 85),       # 23
    ("weather_mixed_peak", 0.45, 0.35, 0.55), # 24
    ("demand_medium_peak", 50, 40, 60),       # 25
    ("demand_low_low", 0, 0, 5),              # 26
    ("surge_moderate_peak", 1.50, 1.35, 1.65),# 27
    ("surge_high_peak", 2.00, 1.85, 2.20),    # 28
    ("surge_normal_low", 0.80, 0.70, 0.95),   # 29
]
N_GENES = len(GENE_DEFS)
GENE_LOW = np.array([g[2] for g in GENE_DEFS], dtype=float)
GENE_HIGH = np.array([g[3] for g in GENE_DEFS], dtype=float)
GENE_DEFAULTS = np.array([g[1] for g in GENE_DEFS], dtype=float)


def repair_genes(genes):
    """Enforce monotonicity: ensure MF boundary points are in ascending order within each MF."""
    g = np.array(genes, dtype=float)
    g = np.clip(g, GENE_LOW, GENE_HIGH)

    # Traffic Light: g[21] <= 25 <= g[0]
    if g[21] > 25:
        g[21] = 25 - 0.1
    if g[0] < 25:
        g[0] = 25 + 0.1

    # Traffic Moderate: g[1] <= g[22] <= g[2]
    g[1], g[2] = min(g[1], g[2]), max(g[1], g[2])
    if g[22] < g[1]:
        g[22] = g[1] + 1
    if g[22] > g[2]:
        g[22] = g[2] - 1
    g[22] = np.clip(g[22], g[1] + 0.1, g[2] - 0.1)

    # Traffic Heavy: g[3] <= g[23] <= g[4]
    g[3], g[4] = min(g[3], g[4]), max(g[3], g[4])
    if g[23] < g[3]:
        g[23] = g[3] + 1
    if g[23] > g[4]:
        g[23] = g[4] - 1
    g[23] = np.clip(g[23], g[3] + 0.1, g[4] - 0.1)

    # Weather Severe: g[7] <= 0.75 <= g[8]
    if g[7] > 0.75:
        g[7] = 0.75 - 0.01
    if g[8] < 0.75:
        g[8] = 0.75 + 0.01

    # Demand Medium: 20 <= g[25] <= g[10]
    if g[25] < 20:
        g[25] = 20 + 0.1
    if g[25] > g[10]:
        g[25] = g[10] - 0.1
    g[25] = np.clip(g[25], 20.1, g[10] - 0.1)

    # Surge Normal: g[29] <= 1.0 <= 1.2 <= g[13]
    if g[29] > 1.0:
        g[29] = 0.99
    if g[13] < 1.2:
        g[13] = 1.21

    # Surge Moderate: g[14] <= g[27] <= g[15]
    g[14], g[15] = min(g[14], g[15]), max(g[14], g[15])
    if g[27] < g[14]:
        g[27] = g[14] + 0.01
    if g[27] > g[15]:
        g[27] = g[15] - 0.01
    g[27] = np.clip(g[27], g[14] + 0.01, g[15] - 0.01)

    # Surge High: g[16] <= g[28] <= g[17]
    g[16], g[17] = min(g[16], g[17]), max(g[16], g[17])
    if g[28] < g[16]:
        g[28] = g[16] + 0.01
    if g[28] > g[17]:
        g[28] = g[17] - 0.01
    g[28] = np.clip(g[28], g[16] + 0.01, g[17] - 0.01)

    # Surge Critical: g[18] <= g[19] <= g[20]
    g[18], g[20] = min(g[18], g[20]), max(g[18], g[20])
    if g[19] < g[18]:
        g[19] = g[18] + 0.01
    if g[19] > g[20]:
        g[19] = g[20] - 0.01
    g[19] = np.clip(g[19], g[18] + 0.01, g[20] - 0.01)

    return g.tolist()


def build_flc_from_genes(genes):
    """Build a FLC from a gene array (chromosome)."""
    g = np.array(repair_genes(genes), dtype=float)

    traffic = ctrl.Antecedent(np.arange(0, 101, 1), "traffic")
    weather = ctrl.Antecedent(np.arange(0, 1.01, 0.01), "weather")
    demand = ctrl.Antecedent(np.arange(0, 101, 1), "demand")
    surge = ctrl.Consequent(np.arange(1.0, 3.01, 0.01), "surge")

    traffic["VeryLight"] = fuzz.trimf(traffic.universe, [0, 0, 20])
    traffic["Light"] = fuzz.trimf(traffic.universe, [float(g[21]), 25, float(g[0])])
    traffic["Moderate"] = fuzz.trimf(traffic.universe, [float(g[1]), float(g[22]), float(g[2])])
    traffic["Heavy"] = fuzz.trimf(traffic.universe, [float(g[3]), float(g[23]), float(g[4])])
    traffic["Gridlock"] = fuzz.trimf(traffic.universe, [float(g[5]), 100, 100])

    weather["Clear"] = fuzz.trapmf(weather.universe, [0.0, 0.0, 0.2, float(g[6])])
    weather["Mixed"] = fuzz.trimf(weather.universe, [0.2, float(g[24]), 0.65])
    weather["Severe"] = fuzz.trapmf(weather.universe, [float(g[7]), 0.75, float(g[8]), float(g[8])])

    demand["Low"] = fuzz.trimf(demand.universe, [float(g[26]), float(g[26]), float(g[9])])
    demand["Medium"] = fuzz.trimf(demand.universe, [20, float(g[25]), float(g[10])])
    demand["High"] = fuzz.trimf(demand.universe, [float(g[11]), float(g[12]), float(g[12])])

    surge["Normal"] = fuzz.trapmf(surge.universe, [float(g[29]), 1.0, 1.2, float(g[13])])
    surge["Moderate"] = fuzz.trimf(surge.universe, [float(g[14]), float(g[27]), float(g[15])])
    surge["High"] = fuzz.trimf(surge.universe, [float(g[16]), float(g[28]), float(g[17])])
    surge["Critical"] = fuzz.trapmf(surge.universe, [float(g[18]), float(g[19]), float(g[20]), float(g[20])])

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

    sys = ctrl.ControlSystem(rules)
    sim = ctrl.ControlSystemSimulation(sys)
    return sim


def load_eval_data(n=500):
    """Load a fixed sample for fitness evaluation."""
    df = pd.read_csv(os.path.join(DATASETS_DIR, "flc_data.csv"))
    return df.sample(n=min(n, len(df)), random_state=SEED)


def compute_mse(sim, eval_df):
    """Compute MSE between FLC surge and actual surge_multiplier."""
    traffic_vals = eval_df["traffic_level_encoded"].values * 25.0 + 12.5
    weather_vals = eval_df["weather_severity"].values
    demand_vals = eval_df["demand_index"].fillna(0).values
    actual = eval_df["surge_multiplier"].values

    mse_total = 0.0
    valid = 0
    for i in range(len(eval_df)):
        try:
            sim.input["traffic"] = min(100, max(0, traffic_vals[i]))
            sim.input["weather"] = min(1.0, max(0.0, weather_vals[i]))
            sim.input["demand"] = min(100, max(0, demand_vals[i]))
            sim.compute()
            pred = sim.output["surge"]
            mse_total += (pred - actual[i]) ** 2
            valid += 1
        except Exception:
            pass
    if valid == 0:
        return (float("inf"),)
    return (mse_total / valid,)


def run_ga_optimization(pop_size=50, n_gen=100, cx_prob=0.8, mut_prob=0.1, eval_n=500):
    """Run GA to optimize FLC membership parameters."""
    print("=" * 70)
    print("TASK 2B: GA Optimization of FLC Membership Functions")
    print("=" * 70)

    print(f"\n  Population: {pop_size}  |  Generations: {n_gen}")
    print(f"  Chromosome: {N_GENES} genes  |  Evaluation samples: {eval_n}")

    print("\n[1] Loading evaluation data...")
    eval_df = load_eval_data(n=eval_n)
    print(f"  Loaded {len(eval_df)} rows")

    # ── Baseline MSE with default parameters ──
    print("\n[2] Computing baseline MSE (default parameters)...")
    default_sim = build_flc_from_genes(GENE_DEFAULTS)
    baseline_mse = compute_mse(default_sim, eval_df)[0]
    print(f"  Baseline MSE: {baseline_mse:.6f}")

    # ── Register DEAP types ──
    if "FitnessMin" in creator.__dict__:
        del creator.FitnessMin
    if "Individual" in creator.__dict__:
        del creator.Individual

    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()

    toolbox.register("attr_float", random.uniform, 0.0, 1.0)
    toolbox.register("individual", tools.initRepeat, creator.Individual,
                     toolbox.attr_float, n=N_GENES)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def _eval(individual):
        sim = build_flc_from_genes(individual)
        return compute_mse(sim, eval_df)

    toolbox.register("evaluate", _eval)
    toolbox.register("mate", tools.cxSimulatedBinaryBounded,
                     eta=20.0, low=list(GENE_LOW), up=list(GENE_HIGH))
    toolbox.register("mutate", tools.mutPolynomialBounded,
                     eta=20.0, low=list(GENE_LOW), up=list(GENE_HIGH), indpb=0.1)
    toolbox.register("select", tools.selTournament, tournsize=3)

    # ── Run GA ──
    print(f"\n[3] Running GA ({pop_size} pop × {n_gen} gen)...")
    pop = toolbox.population(n=pop_size)

    for i in range(pop_size):
        for j in range(N_GENES):
            pop[i][j] = random.uniform(GENE_LOW[j], GENE_HIGH[j])

    hof = tools.HallOfFame(2)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)
    stats.register("avg", np.mean)
    stats.register("max", np.max)

    pop, logbook = algorithms.eaMuPlusLambda(
        pop, toolbox, mu=pop_size, lambda_=pop_size,
        cxpb=cx_prob, mutpb=mut_prob, ngen=n_gen,
        stats=stats, halloffame=hof, verbose=True,
    )

    best_genes = list(hof[0])
    best_mse = hof[0].fitness.values[0]

    print(f"\n[4] Results:")
    print(f"  Baseline MSE: {baseline_mse:.6f}")
    print(f"  Optimized MSE: {best_mse:.6f}")
    improvement = (baseline_mse - best_mse) / baseline_mse * 100
    print(f"  Improvement: {improvement:.2f}%")

    # ── Build optimized FLC ──
    optimized_sim = build_flc_from_genes(best_genes)

    # ── Save artifacts ──
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)
    prefix = "ga"

    joblib.dump(optimized_sim, os.path.join(MODELS_DIR, f"{prefix}_optimized_flc.joblib"))
    joblib.dump(default_sim, os.path.join(MODELS_DIR, f"{prefix}_baseline_flc.joblib"))

    results = {
        "baseline_mse": float(baseline_mse),
        "optimized_mse": float(best_mse),
        "improvement_pct": float(improvement),
        "best_genes": [float(g) for g in best_genes],
        "default_genes": GENE_DEFAULTS.tolist(),
        "gene_names": [g[0] for g in GENE_DEFS],
        "pop_size": pop_size,
        "generations": n_gen,
        "fitness_history": logbook,
    }
    with open(os.path.join(TABLES_DIR, f"{prefix}_results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)

    print(f"\nArtifacts saved to {MODELS_DIR}/ and {TABLES_DIR}/")
    print("\n" + "=" * 70)
    print("TASK 2B COMPLETE.")
    print("=" * 70)

    return results


if __name__ == "__main__":
    run_ga_optimization(pop_size=50, n_gen=100, eval_n=500)
