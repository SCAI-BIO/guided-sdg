<picture>
  <source media="(prefers-color-scheme: dark)" srcset="src/agentic_synth_data/images/icon-dark.png">
  <source media="(prefers-color-scheme: light)" srcset="src/agentic_synth_data/images/icon.png">
  <img alt="guided-sdg-image" src="src/agentic_synth_data/images/icon.png">
</picture>

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24500909.svg)](https://doi.org/10.5281/zenodo.24500909)
[![CI](https://github.com/SCAI-BIO/guided-sdg/actions/workflows/ci.yaml/badge.svg)](https://github.com/SCAI-BIO/guided-sdg/actions/workflows/ci.yaml)
[![Release](https://img.shields.io/github/v/release/SCAI-BIO/guided-sdg)](https://github.com/SCAI-BIO/guided-sdg/releases/latest)
[![Python 3.13](https://img.shields.io/badge/python-3.13-blue?logo=python&logoColor=white)](https://www.python.org/)
[![uv](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/astral-sh/uv/main/assets/badge/v0.json)](https://github.com/astral-sh/uv)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/License-GPL--3.0--or--later-blue.svg)](LICENSE)

## About

GuidedSDG is a Large Language Model (LLM) assisted workflow for synthetic tabular data generation and evaluation.

The application guides users through data preparation, generator selection, synthetic data generation, and evaluation. It incorporates human-in-the-loop (HITL) interactions, allowing users to review agent recommendations and revise selected workflow decisions.

## Getting started

The recommended way to run GuidedSDG is using Docker Compose
or Podman Compose. The application comprises two services:

- **guided-sdg:** Streamlit interface and synthetic data generation workflow.
- **sdr:** HTTP API for Synthetic Data Release generators.

For additional setup instructions, local LLM configuration, and local
development, see the [installation guide](docs/installation.md).
For common errors, see the [troubleshooting guide](docs/troubleshooting.md).

### 1. Prerequisites

Install one of the following:
- [Podman](https://podman.io/) with [Podman Compose](https://github.com/containers/podman-compose#installation)
- [Docker](https://docs.docker.com/get-docker/) with [Docker Compose](https://docs.docker.com/compose/install/)

Ensure that you have access to an LLM through a supported
provider (OpenAI-compatible API, Ollama, or LM Studio).

Clone the repository and navigate into the `guided-sdg` directory:

```bash
git clone https://github.com/SCAI-BIO/guided-sdg.git
cd guided-sdg
```

This directory is referred to as the **project root** throughout the documentation. It contains files such as `README.md`, `compose.yaml`, and `pyproject.toml`.

### 2. Configure the LLM

Create a file named `.env` inside the `guided-sdg` directory,
alongside `compose.yaml`.

The following example demonstrates the configuration of an
OpenAI-compatible API:

```dotenv
# Supported LLM providers: openai, ollama, lm-studio
MODEL_PROVIDER=openai
MODEL_ID=your-model-identifier

# Authentication (if required by the provider)
OPENAI_API_KEY=your-api-key

# API endpoint (optional if using the provider's default)
BASE_URL=https://your-provider-endpoint/v1
```

Use the model identifier, credentials, and endpoint supplied by
your provider. Make sure to keep these credentials private.

For Ollama or LM Studio, see
[local LLM configuration](docs/installation.md#2-local-llm-configuration).

### 3. Build and start the application

Run the following commands from the project root.
Execute only the commands corresponding to your installed
container engine.

#### 3.1 Start the container engine

**Podman**

On macOS and Windows, initialize the Podman machine if one
does not already exist and start it if it is stopped.

```bash
podman machine list
podman machine init  # If not already initialized
podman machine start # If the machine is stopped
```

**Docker**

Ensure Docker Desktop or Docker Engine is running before continuing.

#### 3.2 Build the container images

```bash
# Podman
podman compose build

# Docker
docker compose build
```

The initial build may take several minutes, depending on
your system and internet connection.

#### 3.3 Start the containers

```bash
# Podman
podman compose up -d

# Docker
docker compose up -d
```

Once the containers are running, open
[http://localhost:8080](http://localhost:8080) in your browser
to access the GuidedSDG interface.

### 4. Stop the application
```bash
# Podman
podman compose down

# Docker
docker compose down
```

**Note:** The built images are retained, allowing subsequent
launches without rebuilding. Repeat Step 3.2 when changes to
the container images are necessary.

## Workflow:

**Prerequisites:** Load the dataset and configure the LLM.

| Step | Workflow action | User involvement | LLM assistance |
|:----:|-----------------|------------------|----------------|
| | **I. Preferences and data preparation** | | |
| 1 | Select synthesis preferences | Specify preferences | — |
| 2 | Detect and standardize missing-value markers | Review markers | — |
| 3 | Determine Python and semantic data types | Review and correct | Infer semantic types |
| 4 | Select features | Select features | — |
| 5 | Split data into training and test sets | — | — |
| | **II. Generator configuration and generation** | | |
| 6 | Select generator | Approve or override | Recommend generator |
| 7 | Determine missing-value handling strategy, if needed | Approve or override | Recommend strategy |
| 8 | Save prepared dataset and generate metadata | — | — |
| 9 | Generate synthetic data | — | — |
| | **III. Evaluation and reporting** | | |
| 10 | Calculate fidelity and privacy metrics | — | — |
| 11 | Interpret evaluation results | Review results | Interpret metrics and recommend improvements |
| 12 | Generate workflow report | — | — |
| 13 | Revise or finalize | Select next action | — |
| ↻ | **Optional iterative improvement** | Select and approve revision | Recommend revision options |

## Limitations
- **Input data:** GuidedSDG currently supports structured tabular data. It is not designed for unstructured data or longitudinal data requiring explicit temporal modeling.
- **LLM reliability:** Workflow execution and recommendation quality depend on the selected model's capabilities and instruction adherence. Invalid or inconsistent responses may require retries or prevent workflow completion.
- **Computational resources:** Execution time and memory requirements vary depending on dataset size, generator configuration, and the selected LLM.
- **Data governance:** Information derived from the dataset may be transmitted to the configured LLM provider (numeric summary statistics). When working with sensitive data, users must ensure that the deployment complies with applicable data protection requirements.

## Project structure
```bash
guided-sdg
├── compose.yaml # Container configuration
├── .env # LLM API configuration
├── data # Input and prepared datasets
├── demo_data # Example dataset
│   └── mix_titanic.csv
├── notebooks # Example workflow notebook
├── output # Versioned generation results
│   └── version_1
│       ├── synthetic_*_*_v*.csv # Generated synthetic dataset
│       ├── plots # Evaluation visualizations
│       └── report_*.md # Workflow report
├── README.md
├── docs/
│   ├── installation.md
│   └── troubleshooting.md
├── sdr_service # Synthetic data generator service
└── src
    └── agentic_synth_data
```

## References
- **Syndat:** Adams, T., Birkenbihl, C., Otte, K., et al. (2025).
  *On the fidelity versus privacy and utility trade-off of synthetic patient data*.
  iScience, 28.
  [Publication](https://doi.org/10.1016/j.isci.2025.112382) |
  [GitHub](https://github.com/SCAI-BIO/syndat)
- **Anonymeter:** Giomi, M., Boenisch, F., Wehmeyer, C., & Tasnádi, B. (2023).
  *A Unified Framework for Quantifying Privacy Risk in Synthetic Data*.
  Proceedings on Privacy Enhancing Technologies.
  [Publication](https://doi.org/10.56553/popets-2023-0055) |
  [GitHub](https://github.com/statice/anonymeter)
- **Synthetic Data Release:** Stadler, T., Oprisanu, B., & Troncoso, C. (2022).
  *Synthetic Data – Anonymisation Groundhog Day*.
  31st USENIX Security Symposium.
  [Publication](https://www.usenix.org/conference/usenixsecurity22/presentation/stadler) |
  [GitHub](https://github.com/spring-epfl/synthetic_data_release)
- **Synthetic Data Vault:** N. Patki, R. Wedge and K. Veeramachaneni (2016). *The Synthetic Data Vault*, 2016 IEEE International Conference on Data Science and Advanced Analytics (DSAA). [Conference proceedings](https://ieeexplore.ieee.org/document/7796926) | [GitHub](https://github.com/sdv-dev/sdv)

### Icon attribution
- <a href="https://www.flaticon.com/free-icons/chart" title="chart icons">Chart icons created by mynamepong - Flaticon</a>
