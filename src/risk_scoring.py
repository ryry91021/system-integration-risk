import argparse
import json
from pathlib import Path

import networkx as nx


RISK_WEIGHTS = {
    "in_degree": 0.3,
    "out_degree": 0.2,
    "betweenness": 0.5,
}


def calculate_risk_scores(graph: nx.DiGraph) -> dict:
    """
    Calculates structural risk score for each component with in-degree, out-degree, and betweenness centrality
    Args:
        graph (nx.DiGraph); Directed dependency graph
    Returns:
        dict: weights, component and dependency counts, and component list results with risk score
    """
    n = graph.number_of_nodes()

    if n > 1:
        in_degree = nx.in_degree_centrality(graph)
        out_degree = nx.out_degree_centrality(graph)
    else:
        in_degree = dict.fromkeys(graph.nodes, 0.0)
        out_degree = dict.fromkeys(graph.nodes, 0.0)

    betweenness = nx.betweenness_centrality(graph, normalized=True)
    components = []

    for node, data in graph.nodes(data=True):
        risk_score = (
            RISK_WEIGHTS["in_degree"] * in_degree[node]
            + RISK_WEIGHTS["out_degree"] * out_degree[node]
            + RISK_WEIGHTS["betweenness"] * betweenness[node]
        )

        components.append({
            "id": node,
            "name": data.get("name", node),
            "type": data.get("type"),
            "subsystem": data.get("subsystem"),
            "in_degree_centrality": in_degree[node],
            "out_degree_centrality": out_degree[node],
            "betweenness_centrality": betweenness[node],
            "risk_score": risk_score,
        })

    components.sort(
        key=lambda component: component["risk_score"],
        reverse=True,
    )

    return {
        "weights": RISK_WEIGHTS.copy(),
        "nodes": n,
        "edges": graph.number_of_edges(),
        "components": components,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    graph = nx.read_gexf(args.graph)
    results = calculate_risk_scores(graph)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("Component Risk Rankings\n")

    for rank, component in enumerate(
        results["components"], start=1
    ):
        print(
            f"{rank:>2}. "
            f"{component['name']:<30} "
            f"{component['risk_score']:.4f}"
        )

    print(f"\nRisk scores saved to: {args.output}")