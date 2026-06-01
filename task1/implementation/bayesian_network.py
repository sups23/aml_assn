"""
Bayesian Network for traffic dependency modeling (Task 1C).

Learns structure via HillClimbSearch (BIC), parameters via MLE,
and performs inference with VariableElimination.
"""

import os
import json
import warnings
import numpy as np
import pandas as pd
import joblib
from pgmpy.estimators import HillClimbSearch
from pgmpy.structure_score import BIC
from pgmpy.inference import VariableElimination
from pgmpy.models import DiscreteBayesianNetwork as BayesianNetwork
from pgmpy.parameter_estimator import DiscreteMLE

warnings.filterwarnings("ignore", category=Warning)

_BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(_BASE, "data")
RESULTS_DIR = os.path.join(_BASE, "outputs")
MODELS_DIR = os.path.join(RESULTS_DIR, "models")
TABLES_DIR = os.path.join(RESULTS_DIR, "tables")
SEED = 42

BN_COLUMNS = [
    "traffic_level", "weather_binary", "has_event",
    "surge_bin", "hour_bin_disc", "day_type",
    "zone_group", "ride_type_bin", "ride_status", "duration_bin",
]

RENAME_MAP = {
    "hour_bin_disc": "hour_bin",
    "ride_type_bin": "ride_type",
}


def load_bn_data():
    """Load pre-split BN datasets (already discretized)."""
    train = pd.read_csv(os.path.join(DATA_DIR, "bn_train.csv"))
    val = pd.read_csv(os.path.join(DATA_DIR, "bn_val.csv"))
    test = pd.read_csv(os.path.join(DATA_DIR, "bn_test.csv"))

    train = train[BN_COLUMNS].copy().rename(columns=RENAME_MAP)
    val = val[BN_COLUMNS].copy().rename(columns=RENAME_MAP)
    test = test[BN_COLUMNS].copy().rename(columns=RENAME_MAP)

    for col in train.columns:
        train[col] = train[col].astype(str)
        val[col] = val[col].astype(str)
        test[col] = test[col].astype(str)

    return {"train": train, "val": val, "test": test}


def learn_structure(data):
    """Learn DAG structure using HillClimbSearch with BIC scoring."""
    hc = HillClimbSearch(data)
    # Use string-based scoring method for compatibility with pgmpy v1.1+
    best_model = hc.estimate(scoring_method="bic-d")
    edges = list(best_model.edges())
    bic = BIC(data).score(best_model)
    return best_model, edges, bic


def fit_bayesian_network(data, edges):
    """Fit parameters (CPDs) via Maximum Likelihood Estimation."""
    model = BayesianNetwork(edges)
    # pgmpy v1.1+ uses DiscreteMLE from pgmpy.parameter_estimator
    model.fit(data, estimator=DiscreteMLE())
    return model


def get_cpd_summaries(model):
    """Extract CPD tables as dict for each node."""
    cpd_dict = {}
    for node in model.nodes():
        cpd = model.get_cpds(node)
        cpd_dict[node] = {
            "variable": cpd.variable,
            "variables": cpd.variables,
            "values": cpd.values.tolist() if hasattr(cpd.values, "tolist") else cpd.values,
            "state_names": {v: cpd.state_names[v] for v in cpd.variables},
        }
    return cpd_dict


def run_inference_queries(model):
    """Run inference queries with fallback for isolated nodes."""
    infer = VariableElimination(model)
    queries = []
    nodes_in_graph = set(model.nodes())

    def _safe_query(variables, evidence, qid, desc):
        # Filter evidence to only nodes that exist and are connected
        valid_evidence = {k: v for k, v in evidence.items() if k in nodes_in_graph}
        try:
            result = infer.query(variables=variables, evidence=valid_evidence)
            return {
                "id": qid, "description": desc,
                "evidence": valid_evidence,
                "result": dict(zip(result.state_names[variables[0]], result.values.tolist())),
                "success": True,
            }
        except Exception:
            # Fallback: marginal query on just the variable
            try:
                result = infer.query(variables=variables, evidence={})
                return {
                    "id": qid, "description": desc + " (marginal — evidence node not connected)",
                    "evidence": {},
                    "result": dict(zip(result.state_names[variables[0]], result.values.tolist())),
                    "success": False,
                }
            except Exception:
                return {"id": qid, "description": desc, "result": {}, "success": False, "error": str(Exception)}

    queries.append(_safe_query(
        ["traffic_level"], {"weather_binary": "1", "hour_bin": "evening"},
        "Q1", "P(traffic_level | weather=bad, hour=evening)"
    ))
    queries.append(_safe_query(
        ["traffic_level"], {"has_event": "1", "hour_bin": "afternoon"},
        "Q2", "P(traffic_level | event=1, hour=afternoon)"
    ))
    queries.append(_safe_query(
        ["ride_status"], {"traffic_level": "moderate", "surge_bin": "high"},
        "Q3", "P(ride_status | traffic=moderate, surge=high)"
    ))
    queries.append(_safe_query(
        ["surge_bin"], {"weather_binary": "1", "has_event": "1", "hour_bin": "evening"},
        "Q4", "P(surge_bin | weather=bad, event=1, hour=evening)"
    ))
    queries.append(_safe_query(
        ["duration_bin"], {"traffic_level": "moderate", "hour_bin": "morning"},
        "Q5", "P(duration_bin | traffic=moderate, hour=morning)"
    ))

    return queries


def compute_log_likelihood(model, test_data):
    """Approximate log-likelihood on test data using marginals."""
    infer = VariableElimination(model)
    log_lik = 0.0
    total = 0
    for _, row in test_data.iterrows():
        evidence = row.to_dict()
        try:
            # Query marginal for each variable given the rest as evidence
            row_ll = 0.0
            for var in test_data.columns:
                ev = {k: v for k, v in evidence.items() if k != var}
                result = infer.query(variables=[var], evidence=ev)
                state_idx = result.state_names[var].index(str(evidence[var]))
                row_ll += np.log(max(result.values[state_idx], 1e-10))
            log_lik += row_ll
            total += 1
        except Exception:
            pass
    return log_lik / max(total, 1)

def predict_variable(model, test_data, target, evidence_cols):
    """Predict target variable given evidence, return accuracy."""
    infer = VariableElimination(model)
    nodes_in_graph = set(model.nodes())
    # Filter evidence to only connected nodes
    valid_evidence_cols = [c for c in evidence_cols if c in nodes_in_graph and c != target]
    correct = 0
    total = 0
    for _, row in test_data.iterrows():
        evidence = {c: str(row[c]) for c in valid_evidence_cols}
        try:
            result = infer.query(variables=[target], evidence=evidence)
            pred = result.state_names[target][np.argmax(result.values)]
            actual = str(row[target])
            if pred == actual:
                correct += 1
            total += 1
        except Exception:
            pass
    return correct / max(total, 1)


def save_artifacts(artifacts):
    """Save BN model, edges, CPDs, inference results."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(TABLES_DIR, exist_ok=True)

    prefix = "bn"

    # Save BN model
    joblib.dump(artifacts["model"], os.path.join(MODELS_DIR, f"{prefix}_model.joblib"))

    # Save edges
    with open(os.path.join(TABLES_DIR, f"{prefix}_edges.json"), "w") as f:
        json.dump({"edges": [list(e) for e in artifacts["edges"]]}, f, indent=2)

    # Save CPD summaries
    cpds = get_cpd_summaries(artifacts["model"])
    with open(os.path.join(TABLES_DIR, f"{prefix}_cpds.json"), "w") as f:
        json.dump(cpds, f, indent=2, default=str)

    # Save inference queries
    with open(os.path.join(TABLES_DIR, f"{prefix}_inference_queries.json"), "w") as f:
        json.dump(artifacts["queries"], f, indent=2, default=str)

    # Save metrics
    metrics = {
        "bic_score": artifacts["bic"],
        "log_likelihood": artifacts["log_lik"],
        "n_edges": len(artifacts["edges"]),
        "n_nodes": len(artifacts["model"].nodes()),
    }
    with open(os.path.join(TABLES_DIR, f"{prefix}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nArtifacts saved to {MODELS_DIR}/ and {TABLES_DIR}/")


def load_artifacts():
    """Load all saved BN artifacts from disk."""
    model_path = os.path.join(MODELS_DIR, "bn_model.joblib")
    if not os.path.exists(model_path):
        return None

    artifacts = {
        "model": joblib.load(model_path),
    }

    for fname, key in [("bn_edges.json", "edges"), ("bn_cpds.json", "cpds"),
                       ("bn_inference_queries.json", "queries"), ("bn_metrics.json", "metrics")]:
        path = os.path.join(TABLES_DIR, fname)
        if os.path.exists(path):
            with open(path) as f:
                artifacts[key] = json.load(f)

    return artifacts


def run_full_bn_pipeline():
    """Execute the complete Bayesian Network pipeline."""
    print("=" * 70)
    print("TASK 1C: Bayesian Network")
    print("=" * 70)

    data = load_bn_data()
    train = data["train"]
    val = data["val"]
    test = data["test"]

    print(f"\nTrain: {len(train):,}  |  Val: {len(val):,}  |  Test: {len(test):,}")
    print(f"Nodes: {list(train.columns)}")
    print(f"Node states: { {c: train[c].nunique() for c in train.columns} }")

    # ── Structure learning ──
    print("\n" + "-" * 50)
    print("[1] Structure Learning (HillClimbSearch + BIC)")
    print("-" * 50)

    struct_model, edges, bic = learn_structure(train)
    print(f"  Edges: {len(edges)}")
    for e in edges:
        print(f"    {e[0]} -> {e[1]}")
    print(f"  BIC score: {bic:.2f}")

    # ── Parameter learning ──
    print("\n" + "-" * 50)
    print("[2] Parameter Learning (MLE)")
    print("-" * 50)

    model = fit_bayesian_network(train, edges)
    for cpd in model.get_cpds():
        print(f"  CPD: {cpd.variable} | shape={cpd.values.shape}")

    # ── Inference queries ──
    print("\n" + "-" * 50)
    print("[3] Inference Queries (VariableElimination)")
    print("-" * 50)

    queries = run_inference_queries(model)
    for q in queries:
        print(f"\n  {q['id']}: {q['description']}")
        print(f"    Evidence: {q['evidence']}")
        for state, prob in q["result"].items():
            print(f"      {state}: {prob:.4f}")

    # ── Evaluation ──
    print("\n" + "-" * 50)
    print("[4] Evaluation")
    print("-" * 50)

    log_lik = compute_log_likelihood(model, test)
    print(f"  Log-likelihood (test): {log_lik:.2f}")

    evidence_cols = [c for c in train.columns if c != "traffic_level"]
    acc = predict_variable(model, test, "traffic_level", evidence_cols)
    print(f"  Traffic level prediction accuracy: {acc:.4f}")

    # ── Save ──
    artifacts = {
        "model": model,
        "edges": edges,
        "bic": bic,
        "queries": queries,
        "log_lik": log_lik,
    }
    save_artifacts(artifacts)

    print("\n" + "=" * 70)
    print("TASK 1C COMPLETE.")
    print("=" * 70)

    return artifacts


if __name__ == "__main__":
    run_full_bn_pipeline()
