# System Integration Risk — Validation Log

## 1. Validation Overview

This document records the validation procedures, experimental results, implementation issues, and corrective actions associated with the system integration risk assessment pipeline.

Validation was performed across the following areas:

- LLM-based system information extraction
- Directed dependency graph construction
- Structural risk calculation
- Failure-propagation simulation
- Synthetic dataset generation
- Machine-learning feature preparation
- Graph Convolutional Network training
- Random Forest baseline training
- Held-out model evaluation
- Risk inference and clustering
- End-to-end pipeline integration

## 2. LLM Extraction Validation

### Model Configuration

| Parameter | Value |
|---|---|
| Model | Qwen 3.5 4B |
| Model identifier | `qwen3.5:4b` |
| Execution environment | Ollama |
| Temperature | 0 |
| Output format | Pydantic JSON schema |
| Extraction prompt | `prompts/extraction_prompt.txt` |

Extraction accuracy was evaluated against reference JSON files containing the expected components, directed dependencies, subsystem assignments, and interfaces.

Precision, recall, and F1 scores were calculated for each extraction category. Component names were normalized before comparison to account for differences in generated identifiers, capitalization, and whitespace.

### 2.1 Basic System

- Input: `data/system_description.txt`
- Reference: `data/ground_truth/basic_system.json`

The basic system consists of three components and two directed dependencies:

- API Gateway
- Authentication Service
- PostgreSQL Database

| Experiment | Components F1 | Dependencies F1 | Subsystems F1 | Interfaces F1 |
|---|---:|---:|---:|---:|
| Midterm implementation | 1.00 | 1.00 | 0.00 | 1.00 |
| Expanded extraction prompt | 1.00 | 1.00 | 0.00 | 1.00 |
| Descriptive Pydantic schema | 1.00 | 1.00 | 1.00 | 1.00 |

#### Observed Issue

The original extraction omitted all three explicitly stated subsystem assignments. Additional prompt instructions did not resolve the issue.

#### Corrective Action

The Pydantic subsystem field was changed to a required but nullable field with an explicit description explaining when subsystem membership should be populated.

#### Result

All three subsystem assignments were correctly extracted following the schema modification.

### 2.2 E-Commerce System

- Input: `data/descriptions/ecommerce_system.txt`
- Reference: `data/ground_truth/ecommerce_system.json`

The expanded e-commerce architecture contains 20 components, 24 directed dependencies, and five subsystems.

| Extraction Category | Expected | Extracted | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|
| Components | 20 | 20 | 1.00 | 1.00 | 1.00 |
| Dependencies | 24 | 24 | 1.00 | 1.00 | 1.00 |
| Subsystem assignments | 20 | 20 | 1.00 | 1.00 | 1.00 |
| Interfaces | 24 | 24 | 1.00 | 1.00 | 1.00 |

#### Result

All expected components, dependencies, subsystem assignments, and interfaces were identified without false positives or false negatives in the recorded final extraction.

These results demonstrate successful extraction on a larger and more interconnected architecture than the original midterm example. However, they do not establish perfect extraction accuracy across arbitrary system documentation.

## 3. Dependency Graph Validation

The extracted system information is converted into a directed NetworkX graph.

An edge from component A to component B indicates that component A depends on component B.

Schema validation and graph construction include checks for:

- Duplicate component identifiers
- Invalid dependency references
- Duplicate directed dependencies
- Self-dependencies

| Metric | Basic System | E-Commerce System |
|---|---:|---:|
| Nodes | 3 | 20 |
| Directed edges | 2 | 24 |
| Weakly connected components | 1 | 1 |
| Isolated nodes | 0 | 0 |

Both graphs matched their expected node and edge counts.

Graph visualizations and degree distribution plots were generated and inspected.

## 4. Structural Risk Validation

Structural risk is calculated as a weighted combination of normalized in-degree centrality, out-degree centrality, and betweenness centrality.

The structural risk score is defined as:

$$
R_i = 0.3D_i^{in} + 0.2D_i^{out} + 0.5B_i
$$

| Metric | Weight |
|---|---:|
| In-degree centrality | 0.30 |
| Out-degree centrality | 0.20 |
| Betweenness centrality | 0.50 |

The weights sum to one and were selected to emphasize the structural importance of intermediate components within dependency paths. These weights represent an experimental heuristic rather than empirically established risk coefficients.

For the basic system, the calculated structural risk scores were:

| Component | Structural Risk |
|---|---:|
| Authentication Service | 0.50 |
| PostgreSQL Database | 0.15 |
| API Gateway | 0.10 |

The Authentication Service receives the highest structural risk score because of its intermediate position in the dependency chain.

The structural risk methodology is retained as a comparison benchmark rather than the primary machine-learning target.

## 5. Failure-Propagation Simulation Validation

Failure propagation is evaluated by identifying all components that directly or indirectly depend on a selected failed component.

The initial failed component is excluded from the affected component count.

For a system containing more than one component, failure impact is calculated as:

$$
F_i = \frac{|A_i|}{N-1}
$$

Where:

- $F_i$ is the failure impact of component $i$.
- $A_i$ is the set of components directly or indirectly affected by the failure.
- $N$ is the total number of system components.

For a single-component system, failure impact is defined as zero.

### 5.1 Basic System

| Component | Expected Affected Components | Simulated Affected Components | Failure Impact |
|---|---:|---:|---:|
| PostgreSQL Database | 2 | 2 | 1.00 |
| Authentication Service | 1 | 1 | 0.50 |
| API Gateway | 0 | 0 | 0.00 |

The simulation correctly identifies the PostgreSQL Database as the component with the greatest cascading failure impact.

This differs from the structural risk methodology, which ranks the Authentication Service highest.

### 5.2 E-Commerce System

Selected failure simulation results:

| Component | Affected Components | Failure Impact |
|---|---:|---:|
| User Database | 6 | 0.3158 |
| Catalog Database | 6 | 0.3158 |
| Inventory Database | 5 | 0.2632 |
| Cart Cache | 5 | 0.2632 |
| User Service | 5 | 0.2632 |
| API Gateway | 2 | 0.1053 |
| Web Client | 0 | 0.0000 |

The simulation demonstrates that components with relatively few direct connections may nevertheless have substantial indirect failure impacts.

### 5.3 Structural Risk Comparison

Spearman rank correlation and Kendall tau-b were used to compare structural risk rankings against simulated failure-impact rankings.

| System | Spearman | Kendall |
|---|---:|---:|
| Basic system | 0.5000 | 0.3333 |
| E-commerce system | -0.2850 | -0.2480 |

The results indicate that the selected centrality-based heuristic does not consistently represent cascading failure impact.

Consequently, simulated failure impact was selected as the primary target variable for supervised machine learning.

## 6. Synthetic Dataset Validation

A reproducible synthetic dataset was generated using three architectural patterns:

- Layered architecture
- Shared-service architecture
- Modular architecture

Twenty graphs were generated for each architectural pattern using randomized component counts and dependency relationships.

### Dataset Configuration

| Parameter | Value |
|---|---:|
| Generation seed | 42 |
| Architectural patterns | 3 |
| Graphs per pattern | 20 |
| Total graphs | 60 |
| Total components | 1,401 |
| Total dependencies | 2,467 |

### Dataset Partitioning

| Partition | Graphs | Components | Dependencies |
|---|---:|---:|---:|
| Training | 36 | 871 | 1,533 |
| Validation | 12 | 253 | 445 |
| Testing | 12 | 277 | 489 |
| Total | 60 | 1,401 | 2,467 |

Entire graphs were assigned to individual dataset partitions to prevent components from the same graph from appearing across training, validation, and testing sets.

Dataset loading verified:

- Unique graph identifiers and dataset paths
- Consistency between manifest and graph node counts
- Consistency between manifest and graph edge counts
- Correspondence between component identifiers and simulation labels
- Failure-impact label consistency with graph reachability
- Valid PyTorch Geometric graph representations

All 60 graphs were successfully loaded and validated.

The dataset manifest is stored at `data/generated/manifest.json`.

## 7. Feature Engineering Validation

Each component is represented using 13 numerical input features.

| Feature Category | Number of Features |
|---|---:|
| One-hot encoded component type | 5 |
| One-hot encoded subsystem category | 8 |
| Total | 13 |

Directed dependency relationships are supplied separately to the GCN through an edge-index tensor.

The following variables are excluded from the input feature matrix:

- In-degree centrality
- Out-degree centrality
- Betweenness centrality
- Composite structural risk
- Affected component count
- Simulated failure impact

Simulated failure impact is used exclusively as the supervised learning target.

A representative training graph produced the following tensor dimensions:

| Tensor | Dimensions |
|---|---|
| Node feature matrix | 23 x 13 |
| Directed edge index | 2 x 40 |
| Target vector | 23 |

The feature matrix, edge index, and target vector were successfully constructed and validated.

## 8. Machine-Learning Model Validation

### 8.1 Graph Convolutional Network

The GCN consists of three graph convolutional layers followed by a linear regression output layer.

| Parameter | Value |
|---|---|
| Input features | 13 |
| First hidden layer | 64 |
| Second hidden layer | 64 |
| Third hidden layer | 32 |
| Output features | 1 |
| Trainable parameters | 7,169 |
| Output activation | Sigmoid |
| Dropout | 0.20 |

The initial forward-pass verification confirmed that the model:

- Accepts directed graph inputs
- Produces one prediction per component
- Produces finite numerical values
- Constrains predictions to the interval from zero to one

### 8.2 Random Forest Baseline

A Random Forest regressor was implemented as a non-graph baseline.

Both models receive the same component feature representations and simulation-derived target labels. The Random Forest does not receive graph connectivity information.

The initial Random Forest validation produced the following results:

| Metric | Value |
|---|---:|
| MAE | 0.086243 |
| RMSE | 0.130567 |

### 8.3 Training Configuration

| Parameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Mean Squared Error |
| Learning rate | 0.001 |
| Weight decay | 0.0001 |
| Batch size | 8 graphs |
| Maximum epochs | 300 |
| Early stopping patience | 30 epochs |
| Training seeds | 42, 43, 44, 45, 46 |
| Execution device | CPU |

The best model checkpoint for each seed was selected according to the lowest validation MSE.

### 8.4 Multi-Seed Validation Results

| Seed | Best Epoch | Epochs Trained | GCN MAE | GCN RMSE | Random Forest MAE | Random Forest RMSE |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 155 | 185 | 0.064823 | 0.094831 | 0.086243 | 0.130567 |
| 43 | 189 | 219 | 0.069294 | 0.094524 | 0.086345 | 0.130574 |
| 44 | 222 | 252 | 0.062887 | 0.093613 | 0.086201 | 0.130552 |
| 45 | 278 | 300 | 0.063752 | 0.092264 | 0.086151 | 0.130346 |
| 46 | 253 | 283 | 0.064272 | 0.093503 | 0.086236 | 0.130553 |

The GCN achieved lower validation MAE and RMSE than the Random Forest across all five training seeds.

Seed 45 was selected for subsequent inference because it achieved the lowest validation MSE.

## 9. Held-Out Model Evaluation

Final model evaluation was performed using 12 previously held-out synthetic graphs containing 277 components.

The test dataset was not used for model fitting or checkpoint selection.

### 9.1 Aggregate Results

Results are reported as mean plus or minus sample standard deviation across five training seeds.

| Metric | GCN | Random Forest |
|---|---:|---:|
| MAE | 0.079661 ± 0.001687 | 0.094755 ± 0.000169 |
| MSE | 0.011335 ± 0.000509 | 0.018639 ± 0.000045 |
| RMSE | 0.106444 ± 0.002397 | 0.136523 ± 0.000166 |
| Spearman | 0.885006 ± 0.012167 | 0.850166 ± 0.000000 |
| Kendall | 0.774769 ± 0.013554 | 0.781550 ± 0.000000 |

Prediction error metrics were calculated across test components. Ranking correlations were calculated within individual graphs and subsequently averaged across graphs with defined correlations.

### 9.2 Structural Risk Benchmark

| Metric | Structural Risk | Random Forest | GCN |
|---|---:|---:|---:|
| Spearman | 0.221036 | 0.850166 | 0.885006 |
| Kendall | 0.163491 | 0.781550 | 0.774769 |

Structural risk was evaluated using ranking correlations because its numerical values do not directly represent the proportion of components affected by failure.

### 9.3 Findings

The GCN achieved approximately:

- 15.9% lower MAE than the Random Forest
- 39.2% lower MSE than the Random Forest
- 22.0% lower RMSE than the Random Forest

The GCN also achieved higher average Spearman correlation, while the Random Forest achieved slightly higher average Kendall correlation.

The results support the value of incorporating dependency graph information for predicting simulated component failure impact within the generated architecture dataset.

## 10. Inference and Feature Normalization

The trained GCN was applied to the extracted e-commerce architecture without additional model training.

### Observed Issue

The initial extraction classified all components using a generic component type. Most subsystem names also differed from the categorical vocabulary used during training.

Consequently, many components were encoded using identical fallback feature representations.

Initial GCN predictions were compressed into a narrow range of approximately 0.0093 to 0.0314, substantially underestimating simulated failure impacts.

### Corrective Action

Feature normalization was introduced to map unfamiliar component types and subsystem names into the existing training vocabulary.

| Extracted Attribute | Encoded Category |
|---|---|
| Unrecognized component with database in its name | Database |
| Unrecognized component with cache in its name | Database |
| Unrecognized component with load balancer in its name | Gateway |
| Client Access subsystem | Access |
| Identity subsystem | Applications |
| Commerce subsystem | Applications |

The original extracted graph and trained model parameters were preserved.

### Result

Feature normalization produced a wider distribution of predicted failure impacts and more differentiated component rankings.

However, the normalized predictions substantially overestimated failure impact in the e-commerce system.

The final integrated pipeline produced the following selected results:

| Component | GCN Prediction | Simulated Impact |
|---|---:|---:|
| Inventory Database | 0.7511 | 0.2632 |
| User Database | 0.6065 | 0.3158 |
| Cart Cache | 0.6005 | 0.2632 |
| Inventory Service | 0.5917 | 0.2105 |
| Catalog Database | 0.5773 | 0.3158 |

These findings demonstrate sensitivity to differences between synthetic training architectures and LLM-extracted system descriptions.

The e-commerce system was used as a development and demonstration case rather than an independent held-out test case.

The original and normalized inference outputs were preserved for comparison.

## 11. Risk Clustering and Visualization

K-means clustering was applied to GCN predictions to group components according to similar predicted failure impacts.

The resulting clusters are ordered by their cluster centers and labeled Low, Medium, and High where three distinct clusters are available.

### Observed Issue

The initial directed spring layout produced overlapping components and labels in the e-commerce risk visualization.

### Corrective Action

The visualization was updated to use the Kamada-Kawai layout calculated from an undirected representation of the graph.

The original directed graph remained unchanged for inference and dependency visualization.

### Result

The updated visualization provided clearer separation between components.

Risk clusters represent relative predicted impact within an individual system rather than validated engineering safety thresholds.

## 12. Engineering Feedback Validation

The engineering feedback module generates a Markdown assessment using GCN predictions, structural risk scores, and failure simulation results.

The generated assessment includes:

- System overview
- Highest predicted risks
- Corresponding simulated failure impacts
- Directly affected components
- Engineering recommendations
- Risk methodology comparisons
- Model and simulation limitations

The generated e-commerce assessment was inspected for consistency with the corresponding prediction and simulation outputs.

Recommendations are deterministic and identify areas requiring engineering review, including redundancy, failover, degraded operation, and recovery testing.

The recommendations do not establish that these mechanisms are absent from the analyzed architecture.

## 13. End-to-End Pipeline Validation

The final integrated pipeline was executed using the e-commerce system description and its reference data.

| Pipeline Stage | Validation Status |
|---|---|
| LLM extraction | Passed |
| Reference-based extraction validation | Passed |
| Directed graph construction | Passed |
| Graph statistics | Passed |
| Structural risk scoring | Passed |
| Failure-propagation simulation | Passed |
| Risk methodology comparison | Passed |
| GCN inference | Passed |
| Risk clustering | Passed |
| Network visualization | Passed |
| Engineering feedback generation | Passed |

Final integrated outputs are stored in `outputs/ecommerce_final/`.

## 14. Validation Limitations

- Extraction validation was performed using two controlled system descriptions.
- Component types and descriptions are not independently evaluated by the current extraction F1 metrics.
- The structural risk weights are experimentally selected and are not empirically calibrated.
- Failure simulation assumes that all modeled dependencies are required and that affected components contribute equally to system impact.
- The simulation does not explicitly model redundancy, partial degradation, recovery time, or failure probability.
- The machine-learning dataset consists of synthetic architectures rather than observed operational failure data.
- Held-out test graphs originate from the same three architectural patterns as the training graphs.
- Variation across training seeds does not measure uncertainty across independently generated datasets.
- The GCN has a limited message-passing depth and may not fully represent long dependency chains.
- Inference accuracy is sensitive to component classification and subsystem feature normalization.
- E-commerce inference results demonstrate substantial absolute prediction error despite identifying several important components.
- The deterministic failure simulation provides exact reachability-based impact values under the stated assumptions. The GCN approximates these values and is not demonstrated to outperform the simulation itself.
- Engineering recommendations require subject-matter expert review before implementation.