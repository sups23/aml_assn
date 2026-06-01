"""
CEC 2005 Benchmark Comparison — GA vs PSO (Task 2C).

Compares Genetic Algorithm (DEAP) and Particle Swarm Optimization (pyswarms)
on Sphere and Rastrigin functions at D=2 and D=10 dimensions.
8 experiments × 15 runs = 120 total runs.
"""

import os
import json
import time
import random
import warnings
import numpy as np
import pandas as pd
import joblib

warnings.filterwarnings("ignore")

try:
    from deap import base, creator, tools, algorithms
except ImportError:
    import deap.base as base
    import deap.creator as creator
    import deap.tools as tools
    import deap.algorithms as algorithms

try:
    from pyswarms.single import GlobalBestPSO
except ImportError:
    GlobalBestPSO = None

_BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(_BASE, "results")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
SEED = 42

N_RUNS = 15
POP_SIZE = 50
N_ITER = 200
EVAL_BUDGET = POP_SIZE * N_ITER  # 10,000


def sphere(x):
    """Sphere function: f(x) = sum(x^2). Global min 0 at x=0."""
    return np.sum(x ** 2, axis=-1)


def rastrigin(x):
    """Rastrigin function: f(x) = 10D + sum(x^2 - 10*cos(2*pi*x)). Global min 0 at x=0."""
    d = x.shape[-1]
    return 10 * d + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x), axis=-1)


def sphere_shifted(x, offset):
    """CEC 2005 shifted Sphere."""
    z = x - offset
    val = np.sum(z ** 2, axis=-1)
    return val - 450


def rastrigin_shifted(x, offset):
    """CEC 2005 shifted Rastrigin."""
    z = x - offset
    d = x.shape[-1]
    val = 10 * d + np.sum(z ** 2 - 10 * np.cos(2 * np.pi * z), axis=-1)
    return val - 330


def run_ga(func, dim, bounds, pop_size=50, n_gen=200):
    """Run GA on a benchmark function. Returns best per generation, final best, runtime."""
    if "FitnessMin" in creator.__dict__:
        del creator.FitnessMin
    if "Individual" in creator.__dict__:
        del creator.Individual

    creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
    creator.create("Individual", list, fitness=creator.FitnessMin)

    toolbox = base.Toolbox()

    low, high = bounds
    for i in range(dim):
        toolbox.register(f"attr_{i}", random.uniform, low, high)

    toolbox.register("individual", tools.initCycle, creator.Individual,
                     [getattr(toolbox, f"attr_{i}") for i in range(dim)], n=1)
    toolbox.register("population", tools.initRepeat, list, toolbox.individual)

    def _eval(ind):
        return (func(np.array(ind)).item(),)

    toolbox.register("evaluate", _eval)
    toolbox.register("mate", tools.cxSimulatedBinaryBounded,
                     eta=20.0, low=low, up=high)
    toolbox.register("mutate", tools.mutPolynomialBounded,
                     eta=20.0, low=low, up=high, indpb=0.1)
    toolbox.register("select", tools.selTournament, tournsize=3)

    pop = toolbox.population(n=pop_size)
    hof = tools.HallOfFame(1)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", np.min)

    best_per_gen = []
    t0 = time.perf_counter()

    for gen in range(n_gen):
        offspring = toolbox.select(pop, len(pop))
        offspring = list(map(toolbox.clone, offspring))

        for c1, c2 in zip(offspring[::2], offspring[1::2]):
            if random.random() < 0.8:
                toolbox.mate(c1, c2)
                del c1.fitness.values
                del c2.fitness.values

        for mutant in offspring:
            if random.random() < 0.1:
                toolbox.mutate(mutant)
                del mutant.fitness.values

        invalid = [ind for ind in offspring if not ind.fitness.valid]
        fitnesses = map(toolbox.evaluate, invalid)
        for ind, fit in zip(invalid, fitnesses):
            ind.fitness.values = fit

        pop[:] = offspring
        hof.update(pop)
        best_per_gen.append(hof[0].fitness.values[0])

    runtime = time.perf_counter() - t0
    return best_per_gen, hof[0].fitness.values[0], runtime


def run_pso(func, dim, bounds, n_particles=50, iters=200):
    """Run PSO on a benchmark function. Returns best per iter, final best, runtime."""
    low, high = bounds
    bounds_pso = (np.full(dim, low), np.full(dim, high))

    options = {"c1": 2.0, "c2": 2.0, "w": 0.7}
    best_per_iter = []

    def _fitness(swarm):
        vals = func(swarm)
        best_per_iter.append(float(np.min(vals)))
        return vals

    t0 = time.perf_counter()
    optimizer = GlobalBestPSO(
        n_particles=n_particles, dimensions=dim, options=options,
        bounds=bounds_pso,
    )
    best_cost, best_pos = optimizer.optimize(_fitness, iters=iters)
    runtime = time.perf_counter() - t0

    if len(best_per_iter) < iters:
        best_per_iter = best_per_iter + [best_per_iter[-1]] * (iters - len(best_per_iter))

    return best_per_iter, float(best_cost), runtime


def run_experiment(func, func_name, dim, algo, algo_name, bounds, n_runs=N_RUNS):
    """Run N_RUNS repetitions of a single experiment."""
    results = []
    for run in range(n_runs):
        random.seed(SEED + run)
        np.random.seed(SEED + run)

        best_hist, best_val, runtime = algo(func, dim, bounds)

        results.append({
            "run": run,
            "best_fitness": float(best_val),
            "convergence_history": [float(v) for v in best_hist],
            "runtime_sec": float(runtime),
        })
        if (run + 1) % 5 == 0 or run == 0:
            print(f"    [{algo_name}][{func_name}][D={dim}] Run {run+1}/{n_runs}: best={best_val:.6f}")

    best_vals = [r["best_fitness"] for r in results]
    agg = {
        "experiment": f"{func_name}_D{dim}_{algo_name}",
        "function": func_name,
        "dimension": dim,
        "algorithm": algo_name,
        "n_runs": n_runs,
        "mean_fitness": float(np.mean(best_vals)),
        "std_fitness": float(np.std(best_vals)),
        "best_fitness": float(np.min(best_vals)),
        "worst_fitness": float(np.max(best_vals)),
        "mean_runtime": float(np.mean([r["runtime_sec"] for r in results])),
        "convergence_runs": [[float(v) for v in r["convergence_history"]] for r in results],
    }
    return agg


def run_full_cec_pipeline():
    """Execute all 8 CEC 2005 benchmark experiments (120 runs total)."""
    print("=" * 70)
    print("TASK 2C: CEC 2005 Benchmark — GA vs PSO")
    print("=" * 70)

    print(f"\n  Experiments: 8 (2 functions × 2 dims × 2 algorithms)")
    print(f"  Runs per experiment: {N_RUNS}")
    print(f"  Total runs: {8 * N_RUNS}")
    print(f"  Evaluation budget: {EVAL_BUDGET:,} per run")

    functions = {
        "Sphere": (sphere, (-100, 100)),
        "Rastrigin": (rastrigin, (-5.12, 5.12)),
    }

    algorithms = {
        "GA": run_ga,
        "PSO": run_pso,
    }

    dimensions = [2, 10]
    all_results = []

    for func_name, (func, bounds) in functions.items():
        for dim in dimensions:
            for algo_name, algo_func in algorithms.items():
                print(f"\n  {'='*50}")
                print(f"  {func_name}  |  D={dim}  |  {algo_name}")
                print(f"  {'='*50}")

                agg = run_experiment(func, func_name, dim, algo_func, algo_name, bounds)
                all_results.append(agg)

    # ── Save ──
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    for agg in all_results:
        run_histories = agg.pop("convergence_runs")
        joblib.dump(run_histories, os.path.join(MODELS_DIR, f"cec_{agg['experiment']}_convergence.joblib"))
        agg["convergence_file"] = f"cec_{agg['experiment']}_convergence.joblib"

    with open(os.path.join(TABLES_DIR, "cec_summary.json"), "w") as f:
        json.dump(all_results, f, indent=2, default=str)

    # ── CSV summary ──
    rows = []
    for agg in all_results:
        rows.append({
            "Experiment": agg["experiment"],
            "Function": agg["function"],
            "Dimension": agg["dimension"],
            "Algorithm": agg["algorithm"],
            "Mean_Fitness": round(agg["mean_fitness"], 6),
            "Std_Fitness": round(agg["std_fitness"], 6),
            "Best_Fitness": round(agg["best_fitness"], 6),
            "Worst_Fitness": round(agg["worst_fitness"], 6),
            "Mean_Runtime_s": round(agg["mean_runtime"], 3),
        })
    pd.DataFrame(rows).to_csv(os.path.join(TABLES_DIR, "cec_summary.csv"), index=False)

    # ── Print summary ──
    print("\n" + "=" * 70)
    print("CEC 2005 BENCHMARK RESULTS")
    print("=" * 70)
    for agg in all_results:
        print(f"\n  {agg['experiment']}")
        print(f"    Mean ± Std: {agg['mean_fitness']:.6f} ± {agg['std_fitness']:.6f}")
        print(f"    Best: {agg['best_fitness']:.6f}  |  Worst: {agg['worst_fitness']:.6f}")
        print(f"    Mean Runtime: {agg['mean_runtime']:.3f}s")

    print(f"\nArtifacts saved to {MODELS_DIR}/ and {TABLES_DIR}/")
    print("\n" + "=" * 70)
    print("TASK 2C COMPLETE.")
    print("=" * 70)

    return all_results


if __name__ == "__main__":
    run_full_cec_pipeline()
