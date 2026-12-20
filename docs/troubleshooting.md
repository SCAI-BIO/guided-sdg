# Troubleshooting guide

This guide addresses common errors encountered when installing,
configuring, or running GuidedSDG.

For installation and configuration instructions, refer to the
[installation guide](installation.md).

## Table of contents

- [Troubleshooting guide](#troubleshooting-guide)
  - [Table of contents](#table-of-contents)
  - [1. Podman connection issues](#1-podman-connection-issues)
  - [2. Podman network issues](#2-podman-network-issues)
  - [3. LLM connection issues](#3-llm-connection-issues)
  - [4. Invalid LLM responses](#4-invalid-llm-responses)
  - [5. Python package import errors](#5-python-package-import-errors)

## 1. Podman connection issues

On macOS and Windows, Podman requires a running Linux virtual machine.

If the following error occurs:

```text
Error: unable to connect to Podman socket
```

Verify the machine status:

```bash
podman machine list
```

Start the machine if it is stopped:

```bash
podman machine start
```

If the machine is already running but the connection fails,
restart it:

```bash
podman machine stop
podman machine start
```

## 2. Podman network issues

When using Podman, network creation may fail if its automatically
assigned subnet conflicts with an existing network.

If the following error occurs:

```text
Error: could not find free subnet from subnet pools
```

Inspect the existing networks:

```bash
podman network ls
```

Create the project's network manually using an available,
non-overlapping subnet. For example:

```bash
podman network create --subnet 172.31.250.0/24 guided-sdg_default
```

Then start the application:

```bash
podman compose up -d
```

## 3. LLM connection issues

If GuidedSDG cannot connect to the configured LLM, verify:

- The model identifier is correct.
- The API credentials are valid, if required.
- The base URL corresponds to the correct API endpoint.
- The LLM server is running and accessible from the execution
  environment.

When running GuidedSDG inside a container, `localhost` refers to
the container itself rather than the host machine.

For locally hosted LLMs running on the host machine, common
alternative hostnames include:

- Podman: `host.containers.internal`
- Docker Desktop: `host.docker.internal`

Depending on the server configuration, additional network
configuration may be required.

## 4. Invalid LLM responses

Depending on the selected LLM, responses may not conform to
the expected format or structure.

If repeated attempts fail, consider using a different model
with stronger instruction-following and structured output
capabilities.

## 5. Python package import errors

When running the Streamlit interface locally, the following
error may occur:

```text
ModuleNotFoundError: No module named 'agentic_synth_data'
```

Ensure that the project dependencies are installed and that
Streamlit is executed using the project's Python environment.

From the `guided-sdg` directory, run:

```bash
uv sync
uv run streamlit run ./src/agentic_synth_data/ui/main.py
```

---

For additional diagnostic information, refer to
[Verify container status](installation.md#3-verify-container-status).
