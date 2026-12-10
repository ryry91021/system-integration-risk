import json
from pathlib import Path
from statistics import mean, stdev

import joblib
import numpy as np
import torch

from scipy.stats import spearmanr, kendalltau

from src.graph_dataset import load_dataset
from src.gnn import RiskGCN


SEEDS = [42, 43, 44, 45, 46]

DATASET_DIR = Path("data/generated")
MODEL_DIR = Path("outputs/ml")


def save_json(data, path):
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def load_gnn(seed):
    checkpoint = torch.load(
        MODEL_DIR / f"seed_{seed}" / "gnn_model.pt",
        map_location="cpu",
        weights_only=True,
    )

    model = RiskGCN(
        input_channels=checkpoint["input_channels"],
        hidden_channels=checkpoint["hidden_channels"],
        dropout=checkpoint["dropout"],
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    return model


def calculate_rank_metrics(actual, predicted):
    # Correlation is undefined for constant values.
    if (
        len(actual) < 2
        or np.ptp(actual) == 0
        or np.ptp(predicted) == 0
    ):
        return {
            "spearman": None,
            "kendall": None,
        }

    return {
        "spearman": float(
            spearmanr(actual, predicted).statistic
        ),
        "kendall": float(
            kendalltau(actual, predicted).statistic
        ),
    }


def calculate_metrics(actual, predicted):
    errors = predicted - actual

    return {
        "mae": float(np.mean(np.abs(errors))),
        "mse": float(np.mean(errors ** 2)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }


def summarize_rankings(graph_results, model_name):
    summary = {}

    for metric in ["spearman", "kendall"]:
        values = [
            result[model_name][metric]
            for result in graph_results
            if result[model_name][metric] is not None
        ]

        summary[metric] = (
            mean(values) if values else None
        )

        summary[f"{metric}_valid_graphs"] = len(values)

    return summary


def load_structural_scores():
    manifest = json.loads(
        (DATASET_DIR / "manifest.json").read_text()
    )

    scores = {}

    for entry in manifest["graphs"]:

        if entry["split"] != "test":
            continue

        risk = json.loads(
            (
                DATASET_DIR
                / entry["path"]
                / "risk_scores.json"
            ).read_text()
        )

        scores[entry["id"]] = {
            component["id"]: component["risk_score"]
            for component in risk["components"]
        }

    return scores


@torch.no_grad()
def evaluate_seed(test_graphs, structural_scores, seed):
    output_dir = MODEL_DIR / f"seed_{seed}"

    gnn = load_gnn(seed)

    baseline = joblib.load(
        output_dir / "random_forest.joblib"
    )

    all_actual = []
    all_gnn = []
    all_baseline = []

    graph_results = []
    component_results = []

    for graph in test_graphs:

        actual = graph.y.numpy()

        gnn_predictions = gnn(
            graph.x,
            graph.edge_index,
        ).numpy()

        baseline_predictions = baseline.predict(
            graph.x.numpy()
        )

        structural_predictions = np.array([
            structural_scores[graph.graph_id][node]
            for node in graph.node_ids
        ])

        for predictions in [
            gnn_predictions,
            baseline_predictions,
            structural_predictions,
        ]:
            assert predictions.shape == actual.shape
            assert np.isfinite(predictions).all()

        all_actual.append(actual)
        all_gnn.append(gnn_predictions)
        all_baseline.append(baseline_predictions)

        graph_results.append({
            "graph_id": graph.graph_id,
            "pattern": graph.pattern,
            "nodes": graph.num_nodes,
            "gnn": {
                **calculate_metrics(
                    actual, gnn_predictions
                ),
                **calculate_rank_metrics(
                    actual, gnn_predictions
                ),
            },
            "random_forest": {
                **calculate_metrics(
                    actual, baseline_predictions
                ),
                **calculate_rank_metrics(
                    actual, baseline_predictions
                ),
            },
            "structural_risk": calculate_rank_metrics(
                actual, structural_predictions
            ),
        })

        for i, node in enumerate(graph.node_ids):

            component_results.append({
                "graph_id": graph.graph_id,
                "component_id": node,
                "actual_failure_impact": float(actual[i]),
                "gnn_prediction": float(gnn_predictions[i]),
                "random_forest_prediction": float(
                    baseline_predictions[i]
                ),
                "structural_risk": float(
                    structural_predictions[i]
                ),
            })

    actual = np.concatenate(all_actual)
    gnn_predictions = np.concatenate(all_gnn)
    baseline_predictions = np.concatenate(all_baseline)

    results = {
        "seed": seed,
        "test_graphs": len(test_graphs),
        "test_nodes": len(actual),
        "gnn": {
            **calculate_metrics(
                actual, gnn_predictions
            ),
            **summarize_rankings(
                graph_results, "gnn"
            ),
        },
        "random_forest": {
            **calculate_metrics(
                actual, baseline_predictions
            ),
            **summarize_rankings(
                graph_results, "random_forest"
            ),
        },
        "structural_risk": summarize_rankings(
            graph_results, "structural_risk"
        ),
        "per_graph": graph_results,
    }

    save_json(
        results,
        output_dir / "test_results.json",
    )

    save_json(
        component_results,
        output_dir / "test_predictions.json",
    )

    return results


def aggregate_results(results):
    summary = {}

    for model in ["gnn", "random_forest"]:
        summary[model] = {}

        for metric in [
            "mae",
            "mse",
            "rmse",
            "spearman",
            "kendall",
        ]:

            values = [
                result[model][metric]
                for result in results
                if result[model][metric] is not None
            ]

            summary[model][metric] = {
                "mean": mean(values) if values else None,
                "std": stdev(values) if len(values) > 1 else None,
                "runs": len(values),
            }

    # Structural risk does not depend on the training seed.
    summary["structural_risk"] = results[0]["structural_risk"]

    return summary


def select_deployment_seed():
    validation_losses = {}

    for seed in SEEDS:

        results = json.loads(
            (
                MODEL_DIR
                / f"seed_{seed}"
                / "training_results.json"
            ).read_text()
        )

        validation_losses[seed] = (
            results["gnn_validation"]["mse"]
        )

    return min(
        validation_losses,
        key=validation_losses.get,
    )


def format_metric(value):
    return (
        f"{value:.6f}"
        if value is not None
        else "N/A"
    )


if __name__ == "__main__":

    torch.set_num_threads(2)

    dataset = load_dataset()
    test_graphs = dataset["test"]

    structural_scores = load_structural_scores()

    # Select the deployment model using validation data,
    # never test-set performance.
    deployment_seed = select_deployment_seed()

    results = []

    print("=" * 65)
    print("HELD-OUT TEST EVALUATION")
    print("=" * 65)

    print(f"Test graphs: {len(test_graphs)}")
    print(
        f"Test nodes: "
        f"{sum(g.num_nodes for g in test_graphs)}"
    )

    for seed in SEEDS:

        result = evaluate_seed(
            test_graphs,
            structural_scores,
            seed,
        )

        results.append(result)

        print(f"\nSeed {seed}")

        for model in ["gnn", "random_forest"]:
            metrics = result[model]

            print(
                f"{model:<15} "
                f"MAE: {metrics['mae']:.6f} | "
                f"RMSE: {metrics['rmse']:.6f} | "
                f"Spearman: "
                f"{format_metric(metrics['spearman'])}"
            )

    summary = aggregate_results(results)

    summary["deployment_seed"] = deployment_seed
    summary["seeds"] = SEEDS

    save_json(
        summary,
        MODEL_DIR / "evaluation_summary.json",
    )

    print("\n" + "=" * 65)
    print("AGGREGATE TEST RESULTS")
    print("=" * 65)

    for model in ["gnn", "random_forest"]:

        print(f"\n{model.upper()}")

        for metric, values in summary[model].items():

            avg = format_metric(values["mean"])
            std = format_metric(values["std"])

            print(f"{metric:<12}: {avg} +/- {std}")

    print("\nSTRUCTURAL RISK BENCHMARK")

    for metric in ["spearman", "kendall"]:

        value = summary["structural_risk"][metric]

        print(
            f"{metric:<12}: "
            f"{format_metric(value)}"
        )

    print(f"\nSelected deployment seed: {deployment_seed}")

    print("\nEvaluation completed successfully.")
    print(f"Results saved to {MODEL_DIR}")
    print("=" * 65)