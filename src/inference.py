import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import torch

from matplotlib.patches import Patch
from sklearn.cluster import KMeans

from src.graph_dataset import graph_to_data
from src.evaluate import load_gnn


MODEL_DIR = Path("outputs/ml")

RISK_COLORS = {
    "Low": "#22c55e",
    "Medium": "#eab308",
    "High": "#ef4444",
    "Unclassified": "#94a3b8",
}


def get_deployment_seed()-> int:
    """
    Reads evaluation summaries and retrieves training seed for deployment
    Returns:
        int: Saved deployment seed value
    """
    summary = json.loads(
        (MODEL_DIR / "evaluation_summary.json").read_text()
    )

    return summary["deployment_seed"]


def cluster_risk(predictions: np.ndarray | list[float])-> list[str]:
    """
    Groups predicted failure impacts with K-means.
    Creates up to 3 clusters and assigns categories based on increasing cluster centers
    Args:
        predictions (np.ndarray | list[float]): predicted component failure impacts
    Returns:
        list[str]: Risk category per prediction, in same order
    """
    values = np.asarray(predictions).reshape(-1, 1)

    n_clusters = min(3, len(np.unique(values)))

    if n_clusters == 1:
        return ["Unclassified"] * len(values)

    model = KMeans(
        n_clusters=n_clusters,
        random_state=42,
        n_init=10,
    )

    clusters = model.fit_predict(values)

    ordered = sorted(
        np.unique(clusters),
        key=lambda c: model.cluster_centers_[c, 0],
    )

    categories = {
        1: ["Unclassified"],
        2: ["Low", "High"],
        3: ["Low", "Medium", "High"],
    }[len(ordered)]

    mapping = dict(zip(ordered, categories))

    return [mapping[c] for c in clusters]


@torch.no_grad()
def predict_risk(graph:nx.DiGraph, seed=None)-> dict:
    """
    Loads trained GCN, converted to model inputs, and predicts component failure impacts.
    Assigns risk clusters and sorts results by impact.
    Args:
        graph (nx.DiGraph): Directed dependency graph with component attributes
        seed (int | None=None): Identifies saved training run to load.
    Returns:
        dict: model, edges and node counts, components/
    """
    if seed is None:
        seed = get_deployment_seed()

    model = load_gnn(seed)

    data = graph_to_data(graph)

    predictions = model(
        data.x,
        data.edge_index,
    ).cpu().numpy()

    clusters = cluster_risk(predictions)

    components = []

    for i, node in enumerate(data.node_ids):
        attributes = graph.nodes[node]

        components.append({
            "id": node,
            "name": attributes.get("name", node),
            "type": attributes.get("type"),
            "subsystem": attributes.get("subsystem"),
            "predicted_risk": float(predictions[i]),
            "risk_cluster": clusters[i],
        })

    components.sort(
        key=lambda c: c["predicted_risk"],
        reverse=True,
    )

    return {
        "model": "RiskGCN",
        "seed": seed,
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "components": components,
    }


def visualize_risk(graph: nx.DiGraph, results: dict, output_path: Path)-> None:
    """
    Draws colored node dependency graph for risk clustering.
    Args:
        graph (nx.DiGraph): Dependency graph
        results (dict): Prediction results for every graph node (predict_risk())
        output_path (pathlib.Path): destination image path
    Returns:
        None: saves locally
    """
    components = {
        c["id"]: c
        for c in results["components"]
    }

    colors = [
        RISK_COLORS[components[node]["risk_cluster"]]
        for node in graph.nodes()
    ]

    labels = {
        node: (
            f"{components[node]['name']}\n"
            f"{components[node]['predicted_risk']:.3f}"
        )
        for node in graph.nodes()
    }

    pos = nx.kamada_kawai_layout(
        graph.to_undirected()
    )

    fig, ax = plt.subplots(figsize=(18, 12))

    nx.draw_networkx(
        graph,
        pos,
        ax=ax,
        labels=labels,
        node_color=colors,
        node_size=900,
        font_size=8,
        edge_color="#94a3b8",
        arrows=True,
        arrowsize=18,
        connectionstyle="arc3,rad=0.05",
    )

    present_clusters = {
        c["risk_cluster"]
        for c in results["components"]
    }

    legend = [
        Patch(color=color, label=category)
        for category, color in RISK_COLORS.items()
        if category in present_clusters
    ]

    ax.legend(
        handles=legend,
        title="Relative Risk Cluster",
    )

    ax.set_title(
        "GCN-Predicted Component Failure Impact",
        fontsize=18,
    )

    ax.margins(0.15)
    ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=300, bbox_inches="tight")

    plt.close(fig)


def run_inference(graph: nx.DiGraph, output_dir: Path, seed: int | None=None)-> dict:
    """
    Runs prediction and visualization process. Creates predicted risk outputs.
    Args: 
        graph (nx.DiGraph: Directed dependency graph
        output_dir (pathlib.Path): Prediction results and visualization
        seed (int | None=None): Saved model seed.
    Returns:
        dict: prediction results from predict_risk()
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    results = predict_risk(graph, seed)

    (output_dir / "predicted_risk.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    visualize_risk(
        graph,
        results,
        output_dir / "predicted_risk.png",
    )

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--graph",
        type=Path,
        required=True,
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
    )

    args = parser.parse_args()

    graph = nx.read_gexf(args.graph)

    results = run_inference(graph, args.output)

    print("=" * 65)
    print("GCN RISK INFERENCE")
    print("=" * 65)

    print(f"Model seed: {results['seed']}")
    print(f"Components: {results['nodes']}")
    print(f"Dependencies: {results['edges']}")

    print("\nPredicted Component Risk:")

    for component in results["components"]:
        print(
            f"{component['name']:<30} "
            f"{component['predicted_risk']:.4f} "
            f"{component['risk_cluster']}"
        )

    print(f"\nResults saved to {args.output}")
    print("=" * 65)