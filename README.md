# Knowledge Graphs for System Integration Risk

EM 626 — Artificial Intelligence and Machine Learning for Systems

## Project Overview

This project implements a hybrid large language model (LLM) and graph-learning pipeline for assessing system integration risk. The objective is to identify components whose failure may have significant cascading effects throughout a system architecture.

Natural-language system descriptions are processed using an LLM to extract components, subsystems, dependencies, and interfaces. The extracted information is represented as a directed knowledge graph, enabling structural analysis, failure-propagation simulation, and graph-based machine learning.

A Graph Convolutional Network (GCN) is trained to predict component-level failure impact using component attributes and dependency relationships. Its performance is evaluated against a non-graph Random Forest baseline and a centrality-based structural risk heuristic.

The system generates risk assessments, network visualizations, and engineering recommendations to support system architecture evaluation.

## System Architecture

The pipeline consists of the following stages:

1. **LLM Extraction:** Extract system components, subsystems, dependencies, and interfaces from natural-language descriptions using Qwen 3.5 4B.
2. **Extraction Validation:** Compare extracted information against optional reference data using precision, recall, and F1 scores.
3. **Knowledge Graph Construction:** Represent components and directed dependencies using NetworkX.
4. **Graph Analysis:** Calculate graph statistics, connectivity, degree distribution, and centrality metrics.
5. **Structural Risk Assessment:** Calculate composite risk scores using weighted centrality metrics.
6. **Failure-Propagation Simulation:** Determine the direct and indirect impact of individual component failures.
7. **Graph-Based Risk Prediction:** Apply a trained GCN to estimate component failure impact.
8. **Risk Clustering:** Group components according to similar predicted failure impacts using K-means.
9. **Visualization:** Generate dependency graphs, risk comparisons, and color-coded risk networks.
10. **Engineering Feedback:** Generate an engineering assessment based on predicted risks and supporting simulation results.

An edge from component A to component B indicates that component A depends on component B. Failure propagation therefore follows dependencies in the reverse direction.

```mermaid
flowchart TD
    A[System Description] --> B[LLM Extraction]
    B --> C[Extraction Validation]
    C --> D[Directed Knowledge Graph]
    D --> E[Graph Statistics]
    D --> F[Structural Risk Assessment]
    D --> G[Failure-Propagation Simulation]
    D --> H[Trained GCN]
    H --> I[Risk Clustering]
    F --> J[Risk Assessment]
    G --> J
    I --> J
    J --> K[Risk Visualization]
    J --> L[Engineering Feedback]
```

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core implementation |
| Ollama | Local LLM execution |
| Qwen 3.5 4B | System information extraction |
| Pydantic | Structured extraction and schema validation |
| NetworkX | Directed graph construction and analysis |
| PyTorch | Neural network implementation and training |
| PyTorch Geometric | Graph convolution and graph data representation |
| Scikit-learn | Random Forest regression and K-means clustering |
| NumPy | Numerical processing |
| SciPy | Statistical analysis and ranking correlations |
| Matplotlib | Graph and experimental visualization |
| Joblib | Random Forest model serialization |

## Prerequisites

The following software is required:

- Python 3.14
- Git
- Ollama
- Qwen 3.5 4B model

The project was developed and tested on macOS using Apple Silicon. Machine-learning training and inference are configured to use the CPU, so a dedicated GPU is not required.

Other operating systems may be used if compatible versions of the required Python dependencies and Ollama are available.

## Installation

### 1. Clone the Repository

```bash
git clone https://github.com/ryry91021/system-integration-risk.git
cd system-integration-risk
```

### 2. Create a Python Virtual Environment

```bash
python3.14 -m venv .venv
```

Activate the virtual environment on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 3. Install Python Dependencies

```bash
python -m pip install -r requirements.txt
```

Verify that the installed dependencies are compatible:

```bash
python -m pip check
```

The exact dependency versions used during development are recorded in `requirements.txt`.

### 4. Install and Configure Ollama

Download and install Ollama:

https://ollama.com/download

Start Ollama and download the required model:

```bash
ollama pull qwen3.5:4b
```

Verify that the model is available:

```bash
ollama list
```

On macOS, Ollama can be started using:

```bash
open -a Ollama
```

Alternatively, when the Ollama server is not already running, start it in a separate terminal:

```bash
ollama serve
```

Ollama must be running when executing the LLM extraction stage or the complete system analysis pipeline.

Ollama is not required for synthetic dataset generation, model training, held-out evaluation, or inference on an existing dependency graph.

## Repository Structure

```text
system-integration-risk/
├── data/
│   ├── descriptions/
│   │   └── ecommerce_system.txt
│   ├── generated/
│   │   ├── train/
│   │   ├── validation/
│   │   ├── test/
│   │   └── manifest.json
│   ├── ground_truth/
│   │   ├── basic_system.json
│   │   └── ecommerce_system.json
│   └── system_description.txt
├── outputs/
│   ├── basic_system/
│   ├── ecommerce_system/
│   ├── ecommerce_system_normalized/
│   ├── ecommerce_final/
│   └── ml/
│       ├── seed_42/
│       ├── seed_43/
│       ├── seed_44/
│       ├── seed_45/
│       ├── seed_46/
│       └── evaluation_summary.json
├── prompts/
│   └── extraction_prompt.txt
├── src/
│   ├── __init__.py
│   ├── baseline.py
│   ├── dataset_generator.py
│   ├── engineering_feedback.py
│   ├── evaluate.py
│   ├── failure_simulation.py
│   ├── gnn.py
│   ├── graph_builder.py
│   ├── graph_dataset.py
│   ├── graph_statistics.py
│   ├── inference.py
│   ├── llm_extractor.py
│   ├── pipeline.py
│   ├── risk_comparison.py
│   ├── risk_scoring.py
│   ├── train.py
│   └── validator.py
├── README.md
├── requirements.txt
└── VALIDATION.md
```

The repository structure above highlights the primary implementation files, datasets, and experiment outputs.

### Source Modules

| Module | Description |
|---|---|
| `llm_extractor.py` | Extracts structured system information using the LLM |
| `validator.py` | Evaluates extraction accuracy against reference data |
| `graph_builder.py` | Constructs directed dependency graphs |
| `graph_statistics.py` | Calculates graph statistics and generates graph visualizations |
| `risk_scoring.py` | Calculates centrality-based structural risk |
| `failure_simulation.py` | Simulates direct and indirect component failure impacts |
| `risk_comparison.py` | Compares structural risk and simulated failure-impact rankings |
| `dataset_generator.py` | Generates reproducible synthetic graph datasets |
| `graph_dataset.py` | Encodes component features and constructs PyTorch Geometric data objects |
| `gnn.py` | Implements the Graph Convolutional Network |
| `baseline.py` | Implements the Random Forest regression baseline |
| `train.py` | Trains models and saves model checkpoints |
| `evaluate.py` | Evaluates models on held-out test graphs |
| `inference.py` | Performs GCN inference, risk clustering, and risk visualization |
| `engineering_feedback.py` | Generates engineering recommendations |
| `pipeline.py` | Integrates the complete system analysis workflow |

## Running the Pipeline

All commands should be executed from the repository root with the Python virtual environment activated.

The integrated pipeline uses the saved model checkpoint selected according to validation performance. The trained model does not need to be retrained before running the pipeline if the existing model artifacts are available.

### Basic System Example

```bash
python -m src.pipeline \
    --input data/system_description.txt \
    --reference data/ground_truth/basic_system.json \
    --output outputs/basic_system_run
```

### E-Commerce System Example

```bash
python -m src.pipeline \
    --input data/descriptions/ecommerce_system.txt \
    --reference data/ground_truth/ecommerce_system.json \
    --output outputs/ecommerce_final_run
```

The e-commerce example contains 20 components, 24 directed dependencies, and five subsystems.

### Analyzing a Custom System

Create a text file containing a system description. The description should identify system components, their subsystem assignments, dependencies, and communication interfaces where applicable.

Run the pipeline using the custom description:

```bash
python -m src.pipeline \
    --input data/descriptions/custom_system.txt \
    --output outputs/custom_system
```

A reference JSON file is optional. When no reference is supplied, extraction validation is skipped.

### Command-Line Arguments

| Argument | Required | Description |
|---|---|---|
| `--input` | Yes | Path to the system description |
| `--reference` | No | Path to reference JSON for extraction validation |
| `--output` | Yes | Directory in which generated results are stored |

### Pipeline Outputs

The pipeline generates the following artifacts:

| Output | Description |
|---|---|
| `extracted_system.json` | Structured LLM extraction |
| `extraction_validation.json` | Extraction precision, recall, and F1 scores when reference data is supplied |
| `system_graph.gexf` | Directed dependency graph |
| `system_graph.png` | Subsystem-colored dependency graph |
| `graph_statistics.json` | Graph connectivity and component statistics |
| `degree_distribution.png` | Component degree distribution |
| `risk_scores.json` | Structural risk scores |
| `failure_simulation.json` | Direct and indirect failure impacts |
| `risk_comparison.json` | Structural risk and failure-impact ranking comparisons |
| `risk_comparison.png` | Component risk comparison chart |
| `risk_correlation.png` | Structural risk versus simulated failure impact |
| `predicted_risk.json` | GCN predictions and risk cluster assignments |
| `predicted_risk.png` | Color-coded GCN risk visualization |
| `engineering_feedback.md` | Engineering risk assessment and recommendations |

Use a separate output directory for new experiments to preserve previous results.

## Dataset Generation

The machine-learning models were trained using 60 synthetic directed dependency graphs distributed across three architectural patterns:

- Layered architecture
- Shared-service architecture
- Modular architecture

Each architecture pattern contains 20 generated graph instances with varying component counts and dependency relationships.

The synthetic dataset can be regenerated using:

```bash
python -m src.dataset_generator
```

The dataset generator uses random seed 42.

The generated dataset contains:

| Dataset Partition | Graphs | Components | Dependencies |
|---|---:|---:|---:|
| Training | 36 | 871 | 1,533 |
| Validation | 12 | 253 | 445 |
| Testing | 12 | 277 | 489 |
| Total | 60 | 1,401 | 2,467 |

Entire graphs are assigned to individual dataset partitions to prevent components from the same graph from appearing in multiple partitions.

Each generated graph includes structural risk scores and simulation-derived failure-impact labels.

The generated dataset is stored in `data/generated/`, and the dataset manifest records graph identifiers, architecture patterns, partition assignments, and graph statistics.

Regenerating the dataset writes to the existing generated dataset directory.

## Dataset Verification and Feature Engineering

The dataset loader converts NetworkX graphs into PyTorch Geometric data objects.

Run the dataset verification module:

```bash
python -m src.graph_dataset
```

Each component is represented using 13 numerical features:

- Five one-hot encoded component type features
- Eight one-hot encoded subsystem category features

Directed dependencies are represented through an edge-index tensor.

The supervised learning target is the simulated fraction of other system components affected by the failure of an individual component.

Centrality metrics, structural risk scores, and simulation results are excluded from the input feature matrix to prevent direct target leakage.

## Machine-Learning Models

### Graph Convolutional Network

The GCN predicts component-level failure impact using component attributes and directed dependency relationships.

The architecture consists of:

- Input layer containing 13 features
- Graph convolutional layer with 64 hidden channels
- Graph convolutional layer with 64 hidden channels
- Graph convolutional layer with 32 hidden channels
- Linear output layer
- Sigmoid activation

The network contains 7,169 trainable parameters.

Model outputs are constrained to values between zero and one.

The GCN forward pass can be verified using:

```bash
python -m src.gnn
```

### Random Forest Baseline

A Random Forest regressor provides a non-graph machine-learning baseline.

The Random Forest receives the same component attributes and failure-impact labels as the GCN but does not receive dependency relationships.

The baseline is configured with 200 estimators, a maximum tree depth of 10, and a minimum of two samples per leaf.

Execute the standalone baseline experiment:

```bash
python -m src.baseline
```

## Model Training

The GCN is trained using supervised learning and Mean Squared Error loss.

### Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 8 graphs |
| Maximum epochs | 300 |
| Early stopping patience | 30 epochs |
| Dropout | 0.20 |
| Device | CPU |

Run a single training experiment:

```bash
python -m src.train
```

Run the complete five-seed training experiment:

```bash
python -m src.train --seeds 42 43 44 45 46
```

For each seed, the training module trains the GCN and Random Forest and saves the model artifacts and validation results.

The best GCN checkpoint for each seed is selected according to the lowest validation MSE.

### Training Outputs

```text
outputs/ml/
└── seed_42/
    ├── gnn_model.pt
    ├── random_forest.joblib
    └── training_results.json
```

Equivalent directories are generated for the remaining training seeds.

Training with an existing seed overwrites the corresponding saved training artifacts.

## Model Evaluation

The trained models are evaluated using 12 held-out test graphs containing 277 components.

Run the complete evaluation:

```bash
python -m src.evaluate
```

The evaluation module requires the saved model artifacts for all five configured training seeds.

The following evaluation metrics are calculated:

| Metric | Description |
|---|---|
| MAE | Mean absolute prediction error |
| MSE | Mean squared prediction error |
| RMSE | Root mean squared prediction error |
| Spearman | Agreement between predicted and simulated risk rankings |
| Kendall tau-b | Pairwise ranking agreement accounting for ties |

Prediction errors are calculated across test components. Ranking correlations are calculated within individual graphs and averaged across graphs with defined correlations.

The evaluation also compares the original structural risk heuristic against the simulated failure-impact rankings.

### Evaluation Outputs

```text
outputs/ml/
├── evaluation_summary.json
├── seed_42/
│   ├── test_results.json
│   └── test_predictions.json
├── seed_43/
├── seed_44/
├── seed_45/
└── seed_46/
```

The evaluation summary contains aggregate performance statistics and the model seed selected for subsequent inference.

Model selection is based on validation performance rather than test-set performance.

## Model Inference

Inference can be performed independently using an existing directed dependency graph.

```bash
python -m src.inference \
    --graph outputs/ecommerce_final/system_graph.gexf \
    --output outputs/ecommerce_inference_run
```

The inference module loads the trained GCN selected through validation performance.

For the recorded experiments, seed 45 was selected.

The module predicts component-level failure impact, performs K-means risk clustering, and generates a color-coded network visualization.

Risk cluster labels represent relative predicted failure impact within the analyzed system rather than absolute engineering safety classifications.

## Experimental Results

### Extraction Accuracy

The final extraction configuration achieved the following results on the basic and e-commerce reference systems:

| System | Components F1 | Dependencies F1 | Subsystems F1 | Interfaces F1 |
|---|---:|---:|---:|---:|
| Basic system | 1.00 | 1.00 | 1.00 | 1.00 |
| E-commerce system | 1.00 | 1.00 | 1.00 | 1.00 |

### Held-Out Model Performance

Results are reported as mean plus or minus sample standard deviation across five training seeds.

| Metric | GCN | Random Forest |
|---|---:|---:|
| MAE | 0.079661 ± 0.001687 | 0.094755 ± 0.000169 |
| MSE | 0.011335 ± 0.000509 | 0.018639 ± 0.000045 |
| RMSE | 0.106444 ± 0.002397 | 0.136523 ± 0.000166 |
| Spearman | 0.885006 ± 0.012167 | 0.850166 ± 0.000000 |
| Kendall | 0.774769 ± 0.013554 | 0.781550 ± 0.000000 |

The GCN achieved approximately 15.9% lower MAE and 22.0% lower RMSE than the Random Forest baseline.

### Risk Ranking Comparison

| Methodology | Spearman | Kendall |
|---|---:|---:|
| Structural risk heuristic | 0.221036 | 0.163491 |
| Random Forest | 0.850166 | 0.781550 |
| GCN | 0.885006 | 0.774769 |

Both machine-learning approaches achieved higher ranking correlations than the original centrality-based structural risk methodology on the held-out synthetic dataset.

The GCN achieved the lowest prediction errors and highest Spearman correlation, while the Random Forest achieved a slightly higher Kendall correlation.

These results support the value of incorporating graph topology into component failure-impact prediction within the evaluated synthetic dataset.

### Example System Visualization

The following visualization illustrates the extracted e-commerce dependency graph, with components colored according to subsystem membership.

![System Dependency Graph](outputs/ecommerce_final/system_graph.png)

The GCN risk visualization displays predicted failure impacts and relative risk cluster assignments.

![GCN Predicted Component Failure Impact](outputs/ecommerce_final/predicted_risk.png)

The e-commerce example demonstrates the integrated pipeline but also exposes prediction calibration and feature-distribution limitations when applying the trained GCN to an extracted architecture.

Additional validation results, observed implementation issues, and corrective actions are documented in [VALIDATION.md](VALIDATION.md).

## Limitations

- Extraction accuracy was evaluated using a limited number of controlled system descriptions and may decrease when processing larger or less explicitly structured documents.
- Component type and description accuracy are not independently measured by the current extraction validation metrics.
- The machine-learning models were trained on synthetic architectures rather than observed operational failure data.
- Held-out test graphs were generated from the same architectural patterns used for training.
- Failure-propagation simulation assumes that all modeled dependencies are required and that all affected components contribute equally to overall impact.
- The simulation does not explicitly account for redundancy, partial system degradation, recovery time, or probabilistic component failures.
- Structural risk weights represent an experimental heuristic and are not empirically calibrated.
- The GCN has a limited message-passing depth and may not fully capture long dependency chains.
- Prediction accuracy is sensitive to differences between synthetic training graphs and LLM-extracted architectures, including unfamiliar component types and subsystem categories.
- Feature normalization improves the compatibility of extracted attributes with the training vocabulary but does not guarantee accurate or calibrated predictions.
- E-commerce inference demonstrated substantial overestimation of absolute failure impact.
- Predicted risk values represent estimated cascading failure impact rather than failure probability.
- Risk clusters are relative to an individual system and should not be interpreted as validated engineering safety thresholds.
- The GCN approximates simulation-derived labels. The deterministic simulation remains the reference method for calculating exact reachability-based failure impact under the stated assumptions.
- Generated engineering recommendations are intended to support engineering review rather than replace subject-matter expertise.