import json
import random
from pathlib import Path

import networkx as nx

from src.failure_simulation import simulate_failures
from src.risk_scoring import calculate_risk_scores


SEED = 42
GRAPHS_PER_PATTERN = 20
OUTPUT_DIR = Path("data/generated")


def add_group(
    graph: nx.DiGraph,
    prefix: str,
    count: int,
    component_type: str,
    subsystem: str,
) -> list[str]:
    """
    Adds group of component nodes into graph. Each node gets an id, name, type, subsystem, and description
    Args:
        graph (nx.DiGraph): working graph for additions. Modified directly
        prefix (str): Prefix used for node IDS and names
        count (int): amount of nodes to add
        component_type (str): Component category assigned to all nodes
        subsystem (str): Subsystem assigned to each node
    Returns:
        list[str]: IDs of added nodes in created order
    """

    nodes = []

    for i in range(count):
        node = f"{prefix}_{i}"
        graph.add_node(
            node,
            name=f"{prefix.replace('_', ' ').title()} {i + 1}",
            type=component_type,
            subsystem=subsystem,
            description=f"{component_type} in {subsystem}",
        )
        nodes.append(node)

    return nodes


def connect_groups(graph: nx.DiGraph, sources: list[str], targets: list[str], rng: random.Random)-> None:
    """
    Adds dependency edges from source to target.
    Connects source to 1-3 randomly selected targets, then adds connections for each
    target to have at least one dependent from source group
    Args:
        graph (nx.DiGraph): Graph to modify directly
        sources (list[str]): Source node IDs
        targets (list[str]): Target node IDs
        rng (random.Random): Random number generator to create connections
    Returns:
        None: updates graph
    """
    for source in sources:
        count = rng.randint(1, min(3, len(targets)))

        for target in rng.sample(targets, count):
            graph.add_edge(source, target, type="depends_on")

    # Ensure every target has at least one dependent.
    for target in targets:
        if not any(graph.has_edge(s, target) for s in sources):
            graph.add_edge(
                rng.choice(sources),
                target,
                type="depends_on",
            )


def generate_layered_graph(rng: random.Random)->nx.DiGraph:
    """
    Creates layered graph with clients, gateways, 2-4 service layers, and databases. 
    Adds dependencies between consecutive layers
    Args:
        rng (random.Random): Controls random group size, number of service layers, and connections
    Returns:
        Generated layered dependency graph
    """
    graph = nx.DiGraph()
    layers = [
        add_group(
            graph, "client", rng.randint(2, 5),
            "client", "Presentation",
        ),
        add_group(
            graph, "gateway", rng.randint(1, 3),
            "gateway", "Access",
        ),
    ]

    for i in range(rng.randint(2, 4)):
        layers.append(
            add_group(
                graph,
                f"service_layer_{i}",
                rng.randint(3, 7),
                "service",
                f"Application Layer {i + 1}",
            )
        )

    layers.append(
        add_group(
            graph, "database", rng.randint(2, 5),
            "database", "Storage",
        )
    )

    for sources, targets in zip(layers, layers[1:]):
        connect_groups(graph, sources, targets, rng)

    return graph


def generate_shared_service_graph(rng: random.Random):
    """
    Clients depend on app, apps depend on services, services depend on databases.
    Each app has 30% chance of receiving database dependency.
    Args:
        rng (random.Random): Controls random group size and dependency connections.
    Returns:
        nx.DiGraph: Shared service graph

    """
    graph = nx.DiGraph()

    clients = add_group(
        graph, "client", rng.randint(2, 5),
        "client", "Access"
    )

    applications = add_group(
        graph, "application", rng.randint(5, 12),
        "service", "Applications"
    )

    shared_services = add_group(
        graph, "shared_service", rng.randint(2, 4),
        "service", "Shared Infrastructure"
    )

    databases = add_group(
        graph, "database", rng.randint(2, 5),
        "database", "Storage"
    )

    connect_groups(graph, clients, applications, rng)
    connect_groups(graph, applications, shared_services, rng)
    connect_groups(graph, shared_services, databases, rng)

    for application in applications:
        if rng.random() < 0.3:
            graph.add_edge(
                application,
                rng.choice(databases),
                type="depends_on"
            )
    return graph


def generate_modular_graph(rng: random.Random)-> nx.DiGraph:
    """
    Creates clients and 3-6 modules, with services and databases.
    Connects services to databases and creates dependency chain.
    Connects clients to module entry points.
    Args:
        rng (random.Random): Controls module counts, component counts, connections, and dependencies
    Returns:
        nx.DiGraph: Generated modular dependency graph
    """
    graph = nx.DiGraph()

    clients = add_group(
        graph, "client", rng.randint(2, 5),
        "client", "Access"
    )

    modules = []

    for i in range(rng.randint(3, 6)):
        subsystem = f"Module {i + 1}"

        services = add_group(
            graph,
            f"module_{i}_service",
            rng.randint(2, 5),
            "service",
            subsystem
        )

        databases = add_group(
            graph,
            f"module_{i}_database",
            rng.randint(1, 3),
            "database",
            subsystem
        )

        connect_groups(graph, services, databases, rng)

        for source, target in zip(services, services[1:]):
            graph.add_edge(
                source,
                target,
                type="depends_on"
            )

        modules.append(services)

    entry_points = [module[0] for module in modules]

    connect_groups(graph, clients, entry_points, rng)

    # Introduce inter-subsystem dependencies.
    for i, module in enumerate(modules[:-1]):
        if rng.random() < 0.7:
            graph.add_edge(
                rng.choice(module),
                rng.choice(modules[i + 1]),
                type="depends_on"
            )

    return graph


GENERATORS = {
    "layered": generate_layered_graph,
    "shared_service": generate_shared_service_graph,
    "modular": generate_modular_graph,
}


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
        json.dumps(data, indent=2),
        encoding="utf-8",
    )


def generate_dataset()-> None:
    """
    Generates all architecture patterns. Creates 20 graphs per pattern.
    Splits each pattern into 12 training, 4 validation, and 4 test graphs
    Returns:
        None: Saves dataset locally
    """
    rng = random.Random(SEED)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    manifest = []

    for pattern, generator in GENERATORS.items():

        indices = list(range(GRAPHS_PER_PATTERN))
        rng.shuffle(indices)

        train = set(indices[:12])
        validation = set(indices[12:16])

        for i in range(GRAPHS_PER_PATTERN):

            if i in train:
                split = "train"
            elif i in validation:
                split = "validation"
            else:
                split = "test"

            graph_id = f"{pattern}_{i:03d}"

            output = OUTPUT_DIR / split / graph_id
            output.mkdir(parents=True, exist_ok=True)

            graph = generator(rng)

            risk = calculate_risk_scores(graph)
            simulation = simulate_failures(graph)

            nx.write_gexf(
                graph,
                output / "system_graph.gexf",
            )

            save_json(
                risk,
                output / "risk_scores.json",
            )

            save_json(
                simulation,
                output / "failure_simulation.json",
            )

            manifest.append({
                "id": graph_id,
                "pattern": pattern,
                "split": split,
                "path": str(output.relative_to(OUTPUT_DIR)),
                "nodes": graph.number_of_nodes(),
                "edges": graph.number_of_edges(),
            })

            print(
                f"{graph_id:<25} "
                f"{split:<12} "
                f"Nodes: {graph.number_of_nodes():<3} "
                f"Edges: {graph.number_of_edges()}"
            )

    save_json(
        {
            "seed": SEED,
            "source": "synthetic",
            "graphs": manifest,
        },
        OUTPUT_DIR / "manifest.json",
    )

    print("\nDataset Summary")
    print(f"Graphs: {len(manifest)}")
    print(f"Nodes: {sum(g['nodes'] for g in manifest)}")
    print(f"Edges: {sum(g['edges'] for g in manifest)}")

    for split in ["train", "validation", "test"]:
        count = sum(g["split"] == split for g in manifest)
        print(f"{split}: {count} graphs")

    print(f"\nDataset saved to {OUTPUT_DIR}")


if __name__ == "__main__":
    generate_dataset()