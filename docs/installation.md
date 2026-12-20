# Installation guide

This guide provides supplementary installation and configuration
instructions for GuidedSDG. For the standard installation process,
refer to the [README](../README.md).

## Table of contents

- [Installation guide](#installation-guide)
  - [Table of contents](#table-of-contents)
  - [1. Verify the installation](#1-verify-the-installation)
    - [Podman](#podman)
    - [Docker](#docker)
  - [2. Local LLM configuration](#2-local-llm-configuration)
    - [2.1 Ollama](#21-ollama)
    - [2.2 LM Studio](#22-lm-studio)
  - [3. Verify container status](#3-verify-container-status)
  - [4. Local development](#4-local-development)
    - [4.1 Install uv](#41-install-uv)
    - [4.2 Install project dependencies](#42-install-project-dependencies)
    - [4.3 Start the Streamlit interface](#43-start-the-streamlit-interface)

## 1. Verify the installation

### Podman

Verify that Podman and its Compose provider are installed:

```bash
podman --version
podman compose version
```

On macOS and Windows, verify that the Podman machine is running:

```bash
podman machine list
```

Verify connectivity to Podman:

```bash
podman info
```

### Docker

Verify that Docker and Docker Compose are installed:

```bash
docker --version
docker compose version
```

If using Docker Desktop, ensure that the application is running.

Verify connectivity to Docker:

```bash
docker info
```

## 2. Local LLM configuration

GuidedSDG supports locally hosted language models through
Ollama and LM Studio.

The model identifier and base URL must correspond to the
configured LLM server and its API endpoint. The base URLs
provided below are examples and must be adapted to the
execution environment.

### 2.1 Ollama

Install and start [Ollama](https://ollama.com/).

Display the available models:

```bash
ollama list
```

If the desired model is not installed, download it:

```bash
ollama pull your-model-identifier
```

Configure the `.env` file using the exact model identifier:

```dotenv
MODEL_PROVIDER=ollama
MODEL_ID=your-model-identifier
BASE_URL=http://localhost:11434
```

### 2.2 LM Studio

Install [LM Studio](https://lmstudio.ai/).

1. Download and load the desired language model.
2. Start the local API server.
3. Identify the model identifier and API endpoint.
4. Configure the `.env` file accordingly.

```dotenv
MODEL_PROVIDER=lm-studio
MODEL_ID=your-model-identifier
BASE_URL=http://localhost:1234/v1
```

**Note:** When running GuidedSDG inside a container, the base URL
must be accessible from the container. GuidedSDG verifies LLM
connectivity during workflow initialization.

## 3. Verify container status

After starting GuidedSDG as described in the README,
verify that both services are running:

```bash
# Podman
podman compose ps

# Docker
docker compose ps
```

To inspect the application logs:

```bash
# Podman
podman compose logs

# Docker
docker compose logs
```

## 4. Local development

These instructions are intended for users who wish to run
the Streamlit interface outside the GuidedSDG application container.

### 4.1 Install uv

Install [uv](https://docs.astral.sh/uv/getting-started/installation/).

Verify the installation:

```bash
uv --version
```

### 4.2 Install project dependencies

From the `guided-sdg` directory, synchronize the project environment:

```bash
uv sync
```

### 4.3 Start the Streamlit interface

Run Streamlit using the project's Python environment:

```bash
uv run streamlit run ./src/agentic_synth_data/ui/main.py
```

Open the URL displayed in the terminal, typically
[http://localhost:8501](http://localhost:8501).

To stop Streamlit, press `Ctrl+C` in the terminal.

**Note:** SDR-based generators require the SDR service to be
running and accessible from the local Python environment.

---

For common installation and execution errors, see the
[troubleshooting guide](troubleshooting.md).
