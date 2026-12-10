import json
from pathlib import Path
from statistics import mean, stdev

import joblib
import numpy as np
import torch

from scipy.stats import spearmanr, kendalltau

from src.graph_dataset import load_dataset
from src.gnn import RiskGCN

from typing import SupportsFloat, cast


SEEDS = [42, 43, 44, 45, 46]

DATASET_DIR = Path("data/generated")
MODEL_DIR = Path("outputs/ml")


def save_json(data, path: Path):
    """
    Serializes data to json.
    Args:
        data (JSON object): Content to save
        path (pathlib.Path): destination file path
    Returns:
        None: Writes data to destination path
    """
    path.write_text(
        json.dumps(data, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def load_gnn(seed: int)-> RiskGCN:
    """
    Loads GCN checkpoint for training seed.
    Reconstructs the model using saved configs, restores weights, and switches to evaluation mode
    Args:
        seed (int): Identifies saved training run to load
    Returns:
        RiskGCN: Loaded model, ready for inference
    """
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


def calculate_rank_metrics(actual: np.ndarray, predicted: np.ndarray)-> dict[str, float | None]:
    """
    Calculates spearman correlation and Kendall tau-b to measure actual and predicted agreement.
    Returns None for both metrics when fewer than two observations or any array is constant
    Args:
        actual (np.ndarray): Actual failure impacts
        predicted (np.ndarray): predictions or structural scores, in same component order
    Returns:
        dict[str, float | None]: Contains `spearman` and `kendall`
    """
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
            cast(SupportsFloat, spearmanr(actual, predicted)[0])
        ),
        "kendall": float(
            cast(SupportsFloat, kendalltau(actual, predicted)[0])
        ),
    }


def calculate_metrics(actual: np.ndarray, predicted: np.ndarray)-> dict[str, float]:
    """
    Calculates MAE, MSE, and RMSE between predictions and actual failures
    Args:
        actual (np.ndarray): Actual failure impacts
        predicted (np.ndarray): Corresponding predicted failure impacts
    Returns:
        dict[str, float]: Contains mae, rmse, and mse values
    """
    errors = predicted - actual
    return {
        "mae": float(np.mean(np.abs(errors))),
        "mse": float(np.mean(errors ** 2)),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
    }


def summarize_rankings(graph_results: list[dict], model_name: str)-> dict[str, float | int | None]:
    """
    Averages selected method's spearman and kendall correlations across graphs.
    Counts how many graphs contribute to each average.
    Args:
        graph_results (list[dict]): Evaluation results
        model_name (str): Method key: `gnn`, `random_forest`, or `structural_risk`
    Returns:
        dict[str, float | int | None]: Contains average correlations and method graph counts.
        Average is `None` when no valid values exist
    """
    summary = {}

    for metric in ["spearman", "kendall"]:
        values = [
            result[model_name][metric]
            for result in graph_results
            if result[model_name][metric] is not None
        ]

        summary[metric] = (mean(values) if values else None)
        summary[f"{metric}_valid_graphs"] = len(values)

    return summary


def load_structural_scores()-> dict[str, dict[str, float]]:
    """
    Reads datasets and loads structural risk scores for graphs in test split
    Returns:
        dict[str, dict[str, float]]: Maps graph id to dictionaries mapping component IDs to structural-risk scores.
    """
    manifest = json.loads((DATASET_DIR / "manifest.json").read_text())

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
def evaluate_seed(
    test_graphs: list, 
    structural_scores: dict[str, dict[str, float]], 
    seed: int
    )-> dict:
    """
    Loads GCN and random forest for training seed and tests on supplied test graphs.
    Calculates prediction error and ranking correlations. Computes overall error across test nodes and averages rank.
    Saves summar results to `test_results.json` and component-level predictions to `test_predictions.json`
    Args:
        test_graphs (list[torch_geometric.data.Data]): Labeled test graphs with features, edges, graph and node IDs and architecture patterns
        structural_scores (dict[str, dict[str, float]]): Structural scores by graph and component ID
        seed (int): Identifies saved models to evaluate
    Returns:
        dict: contains seed, graph and node counts, metrics, and individual graph results.
    """
    output_dir = MODEL_DIR / f"seed_{seed}"

    gnn = load_gnn(seed)
    baseline = joblib.load(output_dir / "random_forest.joblib")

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

        baseline_predictions = baseline.predict(graph.x.numpy())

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

    save_json(results, output_dir / "test_results.json")
    save_json(component_results, output_dir / "test_predictions.json")
    return results


def aggregate_results(results):
    """
    Combines results across training seeds. Calculates each GCN and Random forest
    metric's mean, sample std, and num of valid runs, excluding `None` values
    Args:
        results (list[dict]): Returned by evaluate_seed
    Returns:
        dict: Aggregated model metrics and risk summary.
    """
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


def select_deployment_seed()-> int:
    """
    Reads training result for each seed and selects seed with least GCN MSE
    Returns:
        int: selected seed
    """
    validation_losses: dict[int, float] = {}

    for seed in SEEDS:
        path = MODEL_DIR / f"seed_{seed}" / "training_results.json"
        results = json.loads(path.read_text())
        validation_losses[seed] = results["gnn_validation"]["mse"]

    return min(validation_losses, key=lambda seed: validation_losses[seed])


def format_metric(value: float | None)-> str:
    """
    Formats metric into 6 decimals, or N/a if none
    Args:
        value (float | None): Metric value
    Returns:
        str: formatted values
    """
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

    # Select deployment model using validation data,
    # never test-set performance.
    deployment_seed = select_deployment_seed()

    results = []

    print("=" * 65)
    print("HELD-OUT TEST EVALUATION")
    print("=" * 65)

    print(f"Test graphs: {len(test_graphs)}")
    print(
        f"Test nodes: ",
        sum(len(g.node_ids) for g in test_graphs)
    )

    for seed in SEEDS:

        result = evaluate_seed(
            test_graphs,
            structural_scores,
            seed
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