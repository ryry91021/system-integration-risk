import json
import math
from pathlib import Path

import networkx as nx
import torch
from torch_geometric.data import Data


DATASET_DIR = Path("data/generated")

COMPONENT_TYPES = [
    "client",
    "gateway",
    "service",
    "database",
    "other",
]

SUBSYSTEM_TYPES = [
    "presentation",
    "access",
    "applications",
    "application layer",
    "shared infrastructure",
    "storage",
    "module",
    "other",
]

NUM_FEATURES = len(COMPONENT_TYPES) + len(SUBSYSTEM_TYPES)


def one_hot(value: str, categories: list[str]) -> list[float]:
    """
    Encodes category as list with 1.0 at matching position and 0 elsewhere.
    Unknown values marked as `other`
    Args:
        value (str): Category value to encode
        categories (list[str]): Ordered categories without defining output positions
    Returns:
        list[float]: Encoded values in category order.
    """
    if value not in categories:
        value = "other"

    return [
        float(value == category)
        for category in categories
    ]


def normalize_subsystem(value: str) -> str:
    """
    Removes whitespace lowers case. Groups names with `application layer` or `module` under those categories
    Args:
        value (str): Subsystem name to normalize
    Returns:
        str: Normalized subsystem category
    """
    value = value.strip().lower()

    if value.startswith("application layer"):
        return "application layer"

    if value.startswith("module"):
        return "module"

    return value


def encode_node(attributes: dict) -> list[float]:
    """
    Converts component attributes to numerical features by combining component type and subsystem one-hot encodings
    Normalizes attributes and infers unfamiliar component types. Maps aliasing
    Args:
        attributes (dict): Node attributes with optional `type`, `name`, and `subsystem` or `other`
    Returns:
        list[float]: 5 component type indicators with 8 subsystem indicators
    """
    component_type = (
        attributes.get("type") or "other"
    ).strip().lower()

    name = (
        attributes.get("name") or ""
    ).strip().lower()

    # Resolve generic or unfamiliar component types.
    if component_type not in COMPONENT_TYPES or component_type == "other":
        if "database" in name or "cache" in name:
            component_type = "database"
        elif "gateway" in name or "load balancer" in name:
            component_type = "gateway"
        elif "client" in name:
            component_type = "client"
        elif any(term in name for term in ["service", "provider", "broker"]):
            component_type = "service"
        else:
            component_type = "other"

    subsystem = normalize_subsystem(attributes.get("subsystem") or "other")

    subsystem_aliases = {
        "client access": "access",
        "identity": "applications",
        "commerce": "applications",
    }

    subsystem = subsystem_aliases.get(subsystem, subsystem)

    return (
        one_hot(component_type, COMPONENT_TYPES)
        + one_hot(subsystem, SUBSYSTEM_TYPES)
    )


def graph_to_data(graph: nx.DiGraph, simulation: dict | None = None) -> Data:
    """
    Converts directed NetworkX graph to PyTorch Geometric Data object
    Args:
        graph (nx.DiGraph): Directed dependency graph where nodes contain component attrs.
        simulation (dict | None = None): Simulation results with component IDs and failure impacts
    Returns:
        torch_geometric.data.Data: Contains feature tensor, edge tensor, component count, node IDs, and failure-impact labels 
    Raises:
        ValueError: undirected or empty graphs, duplicate labels, mismatched IDs, incorrect impacts, or invalid structure
    """
    if not graph.is_directed():
        raise ValueError("Expected a directed dependency graph")

    nodes = list(graph.nodes())

    if not nodes:
        raise ValueError("Graph contains no components")

    node_index = {
        node: i for i, node in enumerate(nodes)
    }

    # 1. Construct node feature matrix
    x = torch.tensor(
        [encode_node(graph.nodes[node]) for node in nodes],
        dtype=torch.float32,
    )

    # 2. Construct directed edge indices
    edges = [
        [node_index[source], node_index[target]]
        for source, target in graph.edges()
    ]

    edge_index = (
        torch.tensor(edges, dtype=torch.long)
        .reshape(-1, 2)
        .t()
        .contiguous()
    )

    # 3. Construct PyTorch Geometric data object
    data = Data(
        x=x,
        edge_index=edge_index,
        num_nodes=len(nodes),
        node_ids=nodes,
    )

    # 4. Attach training labels when available
    if simulation is not None:
        components = simulation["components"]

        labels = {
            component["id"]: component["failure_impact"]
            for component in components
        }

        if len(labels) != len(components):
            raise ValueError("Duplicate component labels")

        if set(labels) != set(nodes):
            raise ValueError(
                "Graph nodes and simulation labels do not match"
            )

        # Verify simulation label integrity
        for node in nodes:
            expected = (
                len(nx.ancestors(graph, node))
                / (len(nodes) - 1)
                if len(nodes) > 1
                else 0.0
            )

            actual = labels[node]

            if not math.isclose(
                actual, expected, abs_tol=1e-8
            ):
                raise ValueError(
                    f"Incorrect failure impact for {node}"
                )

        data.y = torch.tensor(
            [labels[node] for node in nodes],
            dtype=torch.float32,
        )

    data.validate(raise_on_error=True)

    return data


def load_dataset(dataset_dir: Path = DATASET_DIR) -> dict[str, list[Data]]:
    """
    Reads manifest.json to load graphs and failure simulation results.
    Converts using `graph_to_data()`
    Args:
        dataset_dir (pathlib.Path): Dataset root directory (`data/generated`)
    Returns:
        dict[str, list[Data]]: Contains train/test, and validation lists of labeled graph objects
    Raises:
        ValueError: Duplicate dataset entries or graph-size mismatches
    """
    manifest = json.loads(
        (dataset_dir / "manifest.json").read_text(
            encoding="utf-8"
        )
    )

    dataset = {
        "train": [],
        "validation": [],
        "test": [],
    }

    seen_ids = set()
    seen_paths = set()

    for entry in manifest["graphs"]:
        graph_id = entry["id"]
        split = entry["split"]

        graph_dir = (
            dataset_dir / entry["path"]
        ).resolve()

        if graph_id in seen_ids or graph_dir in seen_paths:
            raise ValueError(
                f"Duplicate dataset entry: {graph_id}"
            )

        seen_ids.add(graph_id)
        seen_paths.add(graph_dir)

        graph = nx.read_gexf(
            graph_dir / "system_graph.gexf"
        )

        simulation = json.loads(
            (
                graph_dir / "failure_simulation.json"
            ).read_text(encoding="utf-8")
        )

        if graph.number_of_nodes() != entry["nodes"]:
            raise ValueError(
                f"Node count mismatch: {graph_id}"
            )

        if graph.number_of_edges() != entry["edges"]:
            raise ValueError(
                f"Edge count mismatch: {graph_id}"
            )

        data = graph_to_data(graph, simulation)

        data.graph_id = graph_id
        data.pattern = entry["pattern"]

        dataset[split].append(data)

    return dataset


def print_dataset_summary(dataset)-> None:
    """
    Prints graph, node, and edge totals for each split, and feature-category counts.
    Args:
        dataset (dict[str, list[Data]]): Dataset with at least one rtaining graph
    Returns:
        None: Prints summary to stdout
    """
    print("=" * 50)
    print("ML DATASET SUMMARY")
    print("=" * 50)

    for split, graphs in dataset.items():
        nodes = sum(g.num_nodes for g in graphs)
        edges = sum(g.num_edges for g in graphs)

        print(f"\n{split.upper()}")
        print(f"  Graphs: {len(graphs)}")
        print(f"  Nodes: {nodes}")
        print(f"  Edges: {edges}")

    print("\nFeature Configuration")
    print(f"  Component features: {len(COMPONENT_TYPES)}")
    print(f"  Subsystem features: {len(SUBSYSTEM_TYPES)}")
    print(f"  Total features: {NUM_FEATURES}")

    sample = dataset["train"][0]

    print("\nSample Training Graph")
    print(f"  Graph ID: {sample.graph_id}")
    print(f"  Feature matrix: {tuple(sample.x.shape)}")
    print(f"  Edge indices: {tuple(sample.edge_index.shape)}")
    print(f"  Labels: {tuple(sample.y.shape)}")

    print("\nSample Component")
    print(f"  ID: {sample.node_ids[0]}")
    print(f"  Features: {sample.x[0].tolist()}")
    print(f"  Failure impact: {sample.y[0].item():.4f}")

    print("\nDataset loaded and verified successfully.")
    print("=" * 50)


if __name__ == "__main__":
    dataset = load_dataset()
    print_dataset_summary(dataset)