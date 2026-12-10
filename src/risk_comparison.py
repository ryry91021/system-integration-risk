import argparse
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from scipy.stats import spearmanr, kendalltau

from typing import SupportsFloat, cast


def compare_risk(structural: dict, simulation: dict) -> dict:
    """
    Matches structural and simulation risk results by component ID.
    Computes spearman correlation and Kendall tau-b to measure agreement
    Args:
        structural (dict): Structural-risk results with components and risk score values
        simulation (dict): Failure simulation results with components, failure impact, and affected count values
    Returns:
        dict: nodes, spearman rank correlation, kendall tau-b rank correlation, components
    Raises:
        ValueError: two outputs contain different sets of component IDs
    """
    structural_nodes = {
        c["id"]: c for c in structural["components"]
    }

    simulation_nodes = {
        c["id"]: c for c in simulation["components"]
    }

    if structural_nodes.keys() != simulation_nodes.keys():
        raise ValueError("Component IDs do not match")

    components = []

    for node, component in structural_nodes.items():
        components.append({
            "id": node,
            "name": component["name"],
            "risk_score": component["risk_score"],
            "failure_impact": simulation_nodes[node]["failure_impact"],
            "affected_count": simulation_nodes[node]["affected_count"],
        })

    risk = [c["risk_score"] for c in components]
    impact = [c["failure_impact"] for c in components]

    spearman = float(cast(SupportsFloat, spearmanr(risk, impact)[0]))
    kendall = float(cast(SupportsFloat, kendalltau(risk, impact)[0]))

    return {
        "nodes": len(components),
        "spearman": spearman if math.isfinite(spearman) else None,
        "kendall": kendall if math.isfinite(kendall) else None,
        "components": components,
    }


def visualize_comparison(results: dict, output_dir: Path):
    """
    Generates risk correlation and risk comparison charts
    Args:
        results (dict): Comparison results from `compare_risk()`
        output_dir (pathlib.Path): Save destination
    Returns:
        None: Saves locally
    """
    components = results["components"]

    risk = [c["risk_score"] for c in components]
    impact = [c["failure_impact"] for c in components]

    # Scatter plot
    fig, ax = plt.subplots(figsize=(10, 7))

    ax.scatter(
        risk,
        impact,
        s=70,
        alpha=0.7,
        color="#2563eb",
    )

    ax.set_xlabel("Composite Structural Risk")
    ax.set_ylabel("Simulated Failure Impact")
    ax.set_title("Structural Risk vs. Failure Impact")
    ax.grid(alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "risk_correlation.png",
        dpi=300,
    )
    plt.close(fig)

    # Comparative bar chart
    ordered = sorted(
        components,
        key=lambda c: c["failure_impact"],
    )

    names = [c["name"] for c in ordered]
    positions = list(range(len(ordered)))

    fig, ax = plt.subplots(
        figsize=(12, max(5, len(ordered) * 0.45))
    )

    ax.barh(
        [i - 0.18 for i in positions],
        [c["risk_score"] for c in ordered],
        height=0.35,
        label="Structural Risk",
        color="#2563eb",
    )

    ax.barh(
        [i + 0.18 for i in positions],
        [c["failure_impact"] for c in ordered],
        height=0.35,
        label="Failure Impact",
        color="#ea580c",
    )

    ax.set_yticks(positions)
    ax.set_yticklabels(names)
    ax.set_xlabel("Score")
    ax.set_title("Component Risk Comparison")
    ax.legend()
    ax.grid(axis="x", alpha=0.2)

    fig.tight_layout()
    fig.savefig(
        output_dir / "risk_comparison.png",
        dpi=300,
    )
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--risk", type=Path, required=True)
    parser.add_argument("--simulation", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    structural = json.loads(args.risk.read_text())
    simulation = json.loads(args.simulation.read_text())

    results = compare_risk(structural, simulation)

    args.output.mkdir(parents=True, exist_ok=True)

    (args.output / "risk_comparison.json").write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    visualize_comparison(results, args.output)

    print("Risk Comparison")
    print(f"Components: {results['nodes']}")
    print(f"Spearman correlation: {results['spearman']}")
    print(f"Kendall correlation: {results['kendall']}")
    print(f"Results saved to: {args.output}")