from pathlib import Path


def generate_feedback(predictions: dict, simulation: dict, structural: dict)-> str:
    """
    Builds report with:
        - System size and model info
        - up to 5 highest predicted risks, with simulated impacts and risk clusters
        - Details and recommendations for top three risks
        - Top 5 components for each method
        - Limitations
    Matches predictions to simulation results with ids. Uses ordering to identify risks.
    Args:
        predictions (dict): GCN results with system/model metadata, ids, names, predicted impacts, and risk clusters
        simulation (dict): Failure-simulation results with component IDs, names, failure impact, affected count, and directly impacted IDs
        structural: Structural risk results with ranked component list.
    Returns:
        str: Markdown report
    """
    predicted = predictions["components"]
    simulated = {
        c["id"]: c
        for c in simulation["components"]
    }
    names = {
        c["id"]: c["name"]
        for c in predicted
    }
    lines = [
        "# System Integration Risk Assessment",
        "",
        "## System Overview",
        "",
        f"- Components: {predictions['nodes']}",
        f"- Dependencies: {predictions['edges']}",
        f"- Model: {predictions['model']}",
        f"- Model seed: {predictions['seed']}",
        "",
        "## Highest Predicted Risks",
        "",
        "| Component | Predicted Impact | Simulated Impact | Cluster |",
        "|---|---:|---:|---|",
    ]

    for component in predicted[:5]:
        actual = simulated[component["id"]]
        lines.append(
            f"| {component['name']} "
            f"| {component['predicted_risk']:.4f} "
            f"| {actual['failure_impact']:.4f} "
            f"| {component['risk_cluster']} |"
        )
    lines.extend([
        "",
        "## Engineering Recommendations",
        ""
    ])

    for component in predicted[:3]:
        actual = simulated[component["id"]]
        dependents = ", ".join(
            names.get(node, node)
            for node in actual["directly_affected"]
        )
        lines.extend([
            f"### {component['name']}",
            "",
            f"The GCN estimates a failure impact of "
            f"{component['predicted_risk']:.1%}. "
            f"The failure simulation identifies "
            f"{actual['affected_count']} affected components "
            f"({actual['failure_impact']:.1%}).",
            "",
            f"Directly affected components: "
            f"{dependents or 'None'}.",
            "",
            "Recommended actions:",
            "",
            "- Review redundancy and failover mechanisms.",
            "- Assess whether dependent components can operate "
            "in a degraded mode during failure.",
            "- Validate recovery procedures through "
            "controlled failure testing.",
            ""
        ])
    lines.extend([
        "## Methodology Comparison",
        "",
        "Highest-risk components according to each methodology:",
        ""
    ])
    methodologies = {
        "GCN": predicted,
        "Structural risk": structural["components"],
        "Failure simulation": simulation["components"],
    }

    for methodology, components in methodologies.items():
        top_names = ", ".join(
            c["name"] for c in components[:5]
        )
        lines.append(f"- **{methodology}:** {top_names}")
    lines.extend([
        "",
        "## Limitations",
        "",
        "- The GCN was trained on synthetic architectures.",
        "- Failure simulation assumes all dependencies are required.",
        "- Predictions represent estimated failure impact, "
        "not failure probability.",
        "- Risk clusters are relative to the analyzed system.",
        "- Prediction accuracy may decrease on unfamiliar architectures.",
        "- Recommendations require engineering review before implementation."
    ])
    return "\n".join(lines)


def write_engineering_feedback(predictions: dict, simulation: dict, structural: dict, output_dir: Path)-> Path:
    """
    Saves generate_feedback() report to md file
    Args:
        predictions (dict): GCN results with system/model metadata, ids, names, predicted impacts, and risk clusters
        simulation (dict): Failure-simulation results with component IDs, names, failure impact, affected count, and directly impacted IDs
        structural: Structural risk results with ranked component list.
        output_dir (pathlib.Path): Directory where report is saved

    Returns:
        pathlib.Path: Path to saved engineering_feedback.md file
    """
    feedback = generate_feedback(predictions, simulation, structural)

    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "engineering_feedback.md"
    output_path.write_text(feedback, encoding="utf-8")

    return output_path