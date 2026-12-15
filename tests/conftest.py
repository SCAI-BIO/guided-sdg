from contextlib import nullcontext
from unittest.mock import MagicMock

import pandas as pd
import pytest
import streamlit as st

from agentic_synth_data.schemas.synthesis_request import (
    GeneratorConfig, ImputationConfig, MissingValueConfig, PrivacyConfig, SampleSizeConfig,
    SynthesisRequest,
)
from agentic_synth_data.workflow import DataGen


# ============================================================================
# Dataset fixtures
# ============================================================================

@pytest.fixture
def datasets() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Provide representative original and synthetic datasets."""
    real = pd.DataFrame({
        "age": [20, 30, 40, 50, 60, 70],
        "bmi": [21.5, 25.2, 28.1, 26.4, 30.2, 27.3],
        "sex": ["F", "M", "F", "M", "F", "M"],
        "blood_type": ["A", "B", "AB", "O", "A", "B"],
        "severity": ["low", "medium", "high", "low", "medium", "high"],
        "outcome": [True, False, True, False, True, False],
    })

    synth = pd.DataFrame({
        "age": [22, 32, 38, 52, 58, 68],
        "bmi": [22.1, 24.8, 27.9, 26.8, 29.5, 28.0],
        "sex": ["M", "F", "F", "M", "F", "M"],
        "blood_type": ["B", "A", "O", "AB", "B", "A"],
        "severity": ["medium", "low", "high", "medium", "low", "high"],
        "outcome": [False, True, True, False, False, True],
    })

    return real, synth


# ============================================================================
# Synthesis request fixtures
# ============================================================================

@pytest.fixture
def synthesis_request() -> SynthesisRequest:
    """Provide a configured synthesis request for workflow tests."""
    return SynthesisRequest(
        sample_size=SampleSizeConfig(mode="same_as_original",),
        privacy=PrivacyConfig(mode="standard",),
        generator=GeneratorConfig(name="PrivBayes", parameters={},),
        missing_values=MissingValueConfig(
            mode="impute", impute=ImputationConfig(
                method="SimpleImputer",
                categorical_strategy="most_frequent",
                numerical_strategy="mean",
            ),
        ),
    )


@pytest.fixture
def semantic_types() -> dict[str, str]:
    """Provide semantic types for the shared datasets."""
    return {
        "age": "Integer",
        "bmi": "Float",
        "sex": "Categorical",
        "blood_type": "Categorical",
        "severity": "Ordinal",
        "outcome": "Boolean",
    }


@pytest.fixture
def expected_dtypes():
    return {
        "age": "Int64",
        "bmi": "float64",
        "sex": "string",
        "blood_type": "string",
        "severity": "string",
        "outcome": "string",
    }


@pytest.fixture
def syndat_dtypes() -> dict[str, str]:
    """Provide expected storage types for Syndat evaluation."""
    return {
        "age": "Int64",
        "bmi": "float64",
        "sex": "object",
        "blood_type": "object",
        "severity": "object",
        "outcome": "object",
    }


# ============================================================================
# Agent fixtures
# ============================================================================

@pytest.fixture
def mock_agent() -> MagicMock:
    """Provide a mock LangGraph agent."""
    return MagicMock()


@pytest.fixture
def mock_invoke_agent(monkeypatch):
    """Mock the agent invocation helper in a specified module."""
    def setup(module, response):
        mock = MagicMock(return_value=response)
        monkeypatch.setattr(module, "invoke_agent", mock)
        return mock

    return setup


# ============================================================================
# Workflow fixtures
# ============================================================================

@pytest.fixture
def workflow(tmp_path, monkeypatch, datasets, mock_agent) -> DataGen:
    """Provide an initialized workflow without external dependencies."""
    monkeypatch.setattr(
        "agentic_synth_data.workflow.detect_container_runtime",
        lambda: "docker",
    )

    monkeypatch.setattr(
        "agentic_synth_data.workflow.create_model", MagicMock(),
    )

    monkeypatch.setattr(
        "agentic_synth_data.workflow.create_agent", MagicMock(return_value=mock_agent),
    )

    monkeypatch.setattr(
        "agentic_synth_data.workflow.DATA_DIR", tmp_path,
    )

    monkeypatch.setattr(
        "agentic_synth_data.workflow.OUTPUT_DIR", tmp_path,
    )

    real, _ = datasets
    data_path = tmp_path / "test_data.csv"
    real.to_csv(data_path, index=False)

    return DataGen(data_path=str(data_path))


@pytest.fixture
def prepared_workflow(workflow, semantic_types, expected_dtypes) -> DataGen:
    """Provide a workflow with initialized preprocessing state."""
    workflow.load_dataframe()

    workflow.report.prep.populate_dtypes(
        dtypes=expected_dtypes.copy(), stypes=semantic_types.copy(),
    )

    workflow._select_features_and_split(
        df=workflow.source, selected_cols=workflow.source.columns.tolist(),
    )

    return workflow


# ============================================================================
# Streamlit fixtures
# ============================================================================

class MockSessionState(dict):
    """Simulate Streamlit session state."""
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


@pytest.fixture
def mock_session_state(monkeypatch) -> MockSessionState:
    """Provide isolated Streamlit session state."""
    state = MockSessionState()
    monkeypatch.setattr(st, "session_state", state)

    return state


@pytest.fixture
def mock_ui(monkeypatch, mock_session_state) -> MockSessionState:
    """Mock common Streamlit presentation functions."""
    for name in ["write", "info", "warning", "success", "subheader"]:
        monkeypatch.setattr(st, name, MagicMock())

    monkeypatch.setattr(
        st, "spinner", MagicMock(side_effect=lambda *args, **kwargs: nullcontext())
    )

    return mock_session_state
