import argparse
import json
from pathlib import Path

import networkx as nx


def simulate_failures(graph: nx.DiGraph) -> dict:
    """
    Calculates impact of component failure.
    Args:
        graph (nx.DiGraph): System dependency graph where edges point from dependent component to dependency
    Returns:
        dict: contains # of nodes, edges, assumptions, and components sorted by failure impacts
    """
    n = graph.number_of_nodes()
    components = []

    for node, data in graph.nodes(data=True):
        direct = set(graph.predecessors(node))
        affected = nx.ancestors(graph, node)
        indirect = affected - direct

        failure_impact = (
            len(affected) / (n - 1)
            if n > 1
            else 0.0
        )

        components.append({
            "id": node,
            "name": data.get("name", node),
            "subsystem": data.get("subsystem"),
            "directly_affected": sorted(direct),
            "indirectly_affected": sorted(indirect),
            "affected_components": sorted(affected),
            "affected_count": len(affected),
            "failure_impact": failure_impact,
        })

    components.sort(
        key=lambda component: component["failure_impact"],
        reverse=True,
    )

    return {
        "nodes": n,
        "edges": graph.number_of_edges(),
        "assumption": "All dependencies are required",
        "components": components,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--graph", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    graph = nx.read_gexf(args.graph)
    results = simulate_failures(graph)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    args.output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print("Failure Impact Rankings\n")

    for rank, component in enumerate(
        results["components"], start=1
    ):
        print(
            f"{rank:>2}. "
            f"{component['name']:<30} "
            f"{component['failure_impact']:.4f} "
            f"({component['affected_count']} affected)"
        )

    print(f"\nSimulation results saved to: {args.output}")