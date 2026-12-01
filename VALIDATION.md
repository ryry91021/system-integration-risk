# Extraction Validation Log

Model: Qwen 3.5 4B via Ollama
Test input: data/system_description.txt
Reference: data/ground_truth/basic_system.json

| Experiment | Components F1 | Dependencies F1 | Subsystems F1 | Interfaces F1 |
|---|---:|---:|---:|---:|
| Midterm | 1.00 | 1.00 | 0.00 | 1.00 |
| Expanded prompt | 1.00 | 1.00 | 0.00 | 1.00 |
| Descriptive Pydantic schema | 1.00 | 1.00 | 1.00 | 1.00 |

## Findings

The original extraction omitted all three explicitly stated
subsystem assignments. Additional prompt instructions did
not resolve the issue.

Making the subsystem field required but nullable, with an
explicit field description, resulted in all three subsystem
assignments being extracted correctly.

## Limitations

Validation currently covers a single three-component system.
Additional experiments with larger systems and repeated runs
are necessary to establish generalizability.