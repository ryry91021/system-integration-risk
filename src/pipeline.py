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


def save_json(data, path):
    path.write_text(
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def run_pipeline(description_path, reference_path, output_dir):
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

    # 2. Validate extraction
    print("Validating extraction...")

    expected = json.loads(
        reference_path.read_text(encoding="utf-8")
    )

    validation = validate_extraction(expected, extracted)

    save_json(
        validation,
        output_dir / "extraction_validation.json",
    )

    # 3. Build directed graph
    print("Constructing dependency graph...")

    graph = build_graph(system)

    nx.write_gexf(
        graph,
        output_dir / "system_graph.gexf",
    )

    # 4. Calculate graph statistics
    stats = analyze_graph(graph)

    save_json(
        stats,
        output_dir / "graph_statistics.json",
    )

    # 5. Generate visualizations
    visualize_graph(
        graph,
        output_dir / "system_graph.png",
    )

    visualize_degree_distribution(
        stats,
        output_dir / "degree_distribution.png",
    )

    print(f"\nNodes: {graph.number_of_nodes()}")
    print(f"Edges: {graph.number_of_edges()}")

    for category, metrics in validation.items():
        print(f"{category}: F1 = {metrics['f1']:.3f}")

    print(f"\nResults saved to {output_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)

    args = parser.parse_args()

    run_pipeline(
        args.input,
        args.reference,
        args.output,
    )