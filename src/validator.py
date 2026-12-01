import argparse
import json
from pathlib import Path


def normalize(value: str) -> str:
    return " ".join(value.casefold().split())


def extract_entities(system: dict) -> dict:
    id_to_name = {
        node["id"]: normalize(node["name"])
        for node in system["nodes"]
    }

    if len(set(id_to_name.values())) != len(system["nodes"]):
        raise ValueError("Duplicate or ambiguous components")

    components = set(id_to_name.values())

    dependencies = {
        (
            id_to_name[edge["source"]],
            id_to_name[edge["target"]],
        )
        for edge in system["edges"]
    }

    subsystems = {
        (
            id_to_name[node["id"]],
            normalize(node["subsystem"]),
        )
        for node in system["nodes"]
        if node.get("subsystem")
    }

    interfaces = {
        (
            id_to_name[edge["source"]],
            id_to_name[edge["target"]],
            normalize(edge["interface"]),
        )
        for edge in system["edges"]
        if edge.get("interface")
    }

    return {
        "components": components,
        "dependencies": dependencies,
        "subsystems": subsystems,
        "interfaces": interfaces,
    }


def calculate_metrics(expected: set, actual: set) -> dict:
    tp = len(expected & actual)
    fp = len(actual - expected)
    fn = len(expected - actual)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )

    return {
        "expected": len(expected),
        "extracted": len(actual),
        "true_positives": tp,
        "false_positives": fp,
        "false_negatives": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "missing": sorted(expected - actual),
        "unexpected": sorted(actual - expected),
    }


def validate_extraction(expected: dict, actual: dict) -> dict:
    expected_entities = extract_entities(expected)
    actual_entities = extract_entities(actual)

    return {
        category: calculate_metrics(
            expected_entities[category],
            actual_entities[category],
        )
        for category in expected_entities
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--expected",
        default="data/ground_truth/basic_system.json",
    )
    parser.add_argument(
        "--actual",
        default="outputs/extracted_system.json",
    )
    parser.add_argument(
        "--output",
        default="outputs/extraction_validation.json",
    )

    args = parser.parse_args()

    expected = json.loads(Path(args.expected).read_text())
    actual = json.loads(Path(args.actual).read_text())

    results = validate_extraction(expected, actual)

    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(results, indent=2),
        encoding="utf-8",
    )

    print(json.dumps(results, indent=2))
    print(f"\nValidation results saved to: {output}")