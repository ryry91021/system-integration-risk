import json
from pathlib import Path

from ollama import chat
from pydantic import BaseModel, model_validator, Field


class Component(BaseModel):
    id: str
    name: str
    type: str
    description: str
    subsystem: str | None = Field(description=(
        "The explicitly stated subsystem to which this component "
        "belongs. Preserve the subsystem name from the source "
        "description. Use null only if membership is unspecified."
        )
    )


class Dependency(BaseModel):
    source: str
    target: str
    interface: str | None = None


class SystemGraph(BaseModel):
    nodes: list[Component]
    edges: list[Dependency]

    @model_validator(mode="after")
    def validate_graph(self):
        """
        Checks component IDs unique and dependency source and targets exist
        Args:
            self (SystemGraph): system model validated
        Returns:
            SystemGraph: Instance after validations
        """
        ids = [node.id for node in self.nodes]
        if len(ids) != len(set(ids)):
            raise ValueError("Duplicate component IDs")

        valid_ids = set(ids)

        for edge in self.edges:
            if edge.source not in valid_ids:
                raise ValueError(f"Unknown source: {edge.source}")
            if edge.target not in valid_ids:
                raise ValueError(f"Unknown target: {edge.target}")

        return self


SYSTEM_PROMPT = (
    Path(__file__).resolve().parent.parent
    / "prompts"
    / "extraction_prompt.txt"
).read_text(encoding="utf-8")


def extract_system(description: str) -> SystemGraph:
    """
    Sends system description to Ollama from prompt txt and with system output format.
    Args:
        description (str): natural language description of system components, subsystems, dependencies and interfaces.
    Returns:
        SystemGraph: Extracted components and dependencies that after passing validation
    """
    response = chat(
        model="qwen3.5:4b",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": description}
        ],
        format=SystemGraph.model_json_schema(),
        options={"temperature": 0}
    )
    
    message=str(response.message.content)
    return SystemGraph.model_validate_json(message)


if __name__ == "__main__":
    description = Path(
        "data/system_description.txt"
    ).read_text(encoding="utf-8")

    graph = extract_system(description)

    output = Path("outputs/extracted_system.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    output.write_text(
        json.dumps(graph.model_dump(), indent=2),
        encoding="utf-8"
    )

    print(f"Components: {len(graph.nodes)}")
    print(f"Dependencies: {len(graph.edges)}")
    print(f"Saved to: {output}")