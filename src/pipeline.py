import argparse
import json
from pathlib import Path

import networkx as nx

from src.llm_extractor import extract_system
from src.graph_builder import build_graph
from src.graph_statistics import (
    analyze_graph,
    visualize_graph,
    visualize_degree_distribution,
)
from src.validator import validate_extraction
from src.risk_scoring import calculate_risk_scores
from src.failure_simulation import simulate_failures
from src.risk_comparison import compare_risk, visualize_comparison

from src.inference import run_inference
from src.engineering_feedback import write_engineering_feedback


def save_json(data: dict, path: Path):
    """
    Serializes data to json.
    Args:
        data (JSON object): Content to save
        path (pathlib.Path): destination file path
    Returns:
        None: Writes data to destination path
    """
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def run_pipeline(
    description_path: Path,
    reference_path: Path | None,
    output_dir: Path,
):
    """
    Orchestrator running analysis workflow and saves outputs
    Args:
        description_path (pathlib.Path): Path to system description txt file
        reference_path (pathlib.Path | None): Path for evaluating accuracy. Pass none for no comparison
        output_dir: pathlib.Path
    Returns:
        None: Saves locally and prints progress and summary
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    # 1. Extract system information
    print("Extracting system information...")

    description = description_path.read_text(encoding="utf-8")
    system = extract_system(description)
    extracted = system.model_dump()

    save_json(
        extracted,
        output_dir / "extracted_system.json",
    )

    # 2. Validate extraction (optional)
    validation = {}
    if reference_path is not None:
        print("Validating extraction...")

        expected = json.loads(reference_path.read_text(encoding="utf-8"))

        validation = validate_extraction(expected, extracted)

        save_json(validation, output_dir / "extraction_validation.json")
    else:
        print("Skipping extraction validation: no reference provided.")

    # 3. Build directed graph
    print("Constructing dependency graph...")

    graph = build_graph(system)

    nx.write_gexf(graph, output_dir / "system_graph.gexf")

    # 4. Calculate graph statistics
    print("Calculating graph statistics...")

    stats = analyze_graph(graph)

    save_json(stats, output_dir / "graph_statistics.json")

    # 5. Generate graph visualizations
    print("Generating graph visualizations...")

    visualize_graph(graph, output_dir / "system_graph.png")

    visualize_degree_distribution(stats, output_dir / "degree_distribution.png")

    # 6. Calculate structural risk
    print("Calculating structural risk...")

    risk = calculate_risk_scores(graph)

    save_json(risk, output_dir / "risk_scores.json")

    # 7. Simulate component failures
    print("Simulating component failures...")

    simulation = simulate_failures(graph)

    save_json(simulation, output_dir / "failure_simulation.json")

    # 8. Compare risk assessment methodologies
    print("Comparing risk methodologies...")

    comparison = compare_risk(risk, simulation)

    save_json(comparison, output_dir / "risk_comparison.json")

    visualize_comparison(comparison, output_dir)
    print("Predicting component risk using trained GCN...")

    predictions = run_inference(graph, output_dir)

    print("Generating engineering feedback...")

    feedback_path = write_engineering_feedback(
        predictions,
        simulation,
        risk,
        output_dir,
    )

    # 9. Display pipeline summary
    print("\n" + "=" * 50)
    print("PIPELINE SUMMARY")
    print("=" * 50)

    print(f"Nodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")

    if validation:
        print("\nExtraction Validation:")

        for category, metrics in validation.items():
            print(f"  {category}: F1 = {metrics['f1']:.3f}")
    else:
        print("\nExtraction validation skipped.")

    print("\nRisk Comparison:")
    print(f"  Spearman correlation: {comparison['spearman']}")
    print(f"  Kendall correlation: {comparison['kendall']}")
    print("\nHighest Structural Risk:")

    for component in risk["components"][:5]:
        print(
            f"  {component['name']}: "
            f"{component['risk_score']:.4f}"
        )

    print("\nHighest Failure Impact:")

    for component in simulation["components"][:5]:
        print(
            f"  {component['name']}: "
            f"{component['failure_impact']:.4f} "
            f"({component['affected_count']} affected)"
        )

    print("\nHighest GCN-Predicted Risk:")

    for component in predictions["components"][:5]:
        print(
            f"  {component['name']}: "
            f"{component['predicted_risk']:.4f} "
            f"({component['risk_cluster']})"
        )

    print(f"\nEngineering feedback: {feedback_path}")

    print(f"\nResults saved to {output_dir}")
    print("=" * 50)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="System Integration Risk Analysis Pipeline"
    )

    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="System description file",
    )

    parser.add_argument(
        "--reference",
        type=Path,
        default=None,
        help="Optional ground-truth JSON file for extraction validation",
    )

    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output directory",
    )

    args = parser.parse_args()

    run_pipeline(
        args.input,
        args.reference,
        args.output,
    )