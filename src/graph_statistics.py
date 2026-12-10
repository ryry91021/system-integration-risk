
import json
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
from adjustText import adjust_text


def analyze_graph(graph: nx.DiGraph) -> dict:
    """
    Calculates graph size, connectivity, and degree stats
    Args:
        graph (nx.DiGraph): Directed system dependency graph. Node names optional and default to IDs
    Returns:
        dict: Component and dependency count, number of connected groups when edge direction ignored, degree distribution, and components.
    """
    degree_counts = Counter(
        degree for _, degree in graph.degree()
    )

    stats = {
        "nodes": graph.number_of_nodes(),
        "edges": graph.number_of_edges(),
        "weakly_connected_components":
            nx.number_weakly_connected_components(graph),
        "isolated_nodes": list(nx.isolates(graph)),
        "degree_distribution": dict(sorted(degree_counts.items())),
        "components": [
            {
                "id": node,
                "name": graph.nodes[node].get("name", node),
                "in_degree": graph.in_degree(node),
                "out_degree": graph.out_degree(node),
                "total_degree": graph.degree(node),
            }
            for node in graph.nodes()
        ],
    }

    return stats


def visualize_graph(graph: nx.DiGraph, output_path: Path):
    """
    Draws directed graph with nodes colored by subsystem, labels, dependency arrows, and legend
    Args:
        graph (nx.DiGraph): Graph to plot
        output_path (pathlib.Path): Destination 
    Returns:
        None: Saves locally
    """
    fig, ax = plt.subplots(figsize=(18, 12))

    subsystems = sorted({
        data.get("subsystem") or "Unassigned"
        for _, data in graph.nodes(data=True)
    })

    cmap = plt.get_cmap("tab10")

    colors = {
        subsystem: cmap(i % 10)
        for i, subsystem in enumerate(subsystems)
    }

    pos = nx.spring_layout(
        graph,
        seed=42,
        k=2.5,
        iterations=500,
    )

    for subsystem in subsystems:
        nodes = [
            node for node, data in graph.nodes(data=True)
            if (data.get("subsystem") or "Unassigned") == subsystem
        ]

        nx.draw_networkx_nodes(
            graph,
            pos,
            nodelist=nodes,
            node_color=[colors[subsystem]],
            node_size=450,
            edgecolors="white",
            linewidths=1.5,
            label=subsystem,
            ax=ax,
        )

    nx.draw_networkx_edges(
        graph,
        pos,
        arrows=True,
        arrowsize=16,
        node_size=450,
        edge_color="#64748b",
        alpha=0.85,
        width=1.2,
        connectionstyle="arc3,rad=0.08",
        ax=ax,
    )

    texts = []

    for node, (x, y) in pos.items():
        texts.append(
            ax.text(
                x,
                y + 0.06,
                graph.nodes[node].get("name", node),
                fontsize=9,
                ha="center",
                va="bottom",
            )
        )
    ax.margins(0.15)
    ax.legend(
        title="Subsystems",
        loc="upper left",
        frameon=True,
    )
    ax.set_title(
        "System Dependency Graph",
        fontsize=18,
        fontweight="bold",
        pad=20,
    )
    ax.axis("off")

    fig.tight_layout()
    adjust_text(
            texts,
            x=[p[0] for p in pos.values()],
            y=[p[1] for p in pos.values()],
            ax=ax,
            expand=(1.3, 1.5),
            force_text=(0.5, 0.8),
            force_static=(0.5, 0.8),
            arrowprops={
                "arrowstyle": "-",
                "color": "#94a3b8",
                "lw": 0.5,
            },
            target_x=[p[0] for p in pos.values()],
            target_y=[p[1] for p in pos.values()],
            min_arrow_len=10,
        )
    fig.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

def visualize_degree_distribution(stats: dict, output: Path):
    """
    Creates bar chart of total degrees.
    Args:
        stats (dict): Stats with degree distribution mapping.
        output (pathlib.Path): Destination
    Returns:
        None: saves locally
    """
    distribution = stats["degree_distribution"]

    degrees = list(distribution.keys())
    counts = list(distribution.values())

    plt.figure(figsize=(8, 5))
    plt.bar(degrees, counts)
    plt.xticks(degrees)
    plt.xlabel("Node Degree")
    plt.ylabel("Number of Components")
    plt.title("Degree Distribution")
    plt.tight_layout()
    plt.savefig(output, dpi=300)
    plt.close()


if __name__ == "__main__":
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)

    graph = nx.read_gexf(output_dir / "system_graph.gexf")

    stats = analyze_graph(graph)

    (output_dir / "graph_statistics.json").write_text(
        json.dumps(stats, indent=2),
        encoding="utf-8",
    )

    visualize_graph(graph, output_dir / "system_graph.png")
    visualize_degree_distribution(
        stats,
        output_dir / "degree_distribution.png",
    )

    print(json.dumps(stats, indent=2))
    print("Graph visualizations saved.")
