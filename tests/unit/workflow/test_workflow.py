import pandas as pd
import pytest
from unittest.mock import MagicMock
from types import SimpleNamespace


# ============================================================================
# Main workflow
# ============================================================================

def test_workflow_initialization(workflow, mock_agent):
    assert workflow.version_id == 1
    assert workflow.parent_version is None
    assert workflow.request is None
    assert workflow.agent_decision is None
    assert workflow.synthetic is None
    assert workflow.prep_train is None
    assert workflow.agent is mock_agent


def test_workflow_initialization(workflow, mock_agent):
    assert workflow.version_id == 1
    assert workflow.parent_version is None
    assert workflow.request is None
    assert workflow.agent_decision is None
    assert workflow.synthetic is None
    assert workflow.prep_train is None
    assert workflow.agent is mock_agent


def test_load_dataframe(workflow, datasets):
    real, _ = datasets

    result = workflow.load_dataframe()

    pd.testing.assert_frame_equal(result, real)
    pd.testing.assert_frame_equal(workflow.source, real)

    assert workflow.report.input.version_id == 1


@pytest.mark.parametrize(
    "selected_cols",
    [
        ["age", "bmi"],
        ["age", "sex", "severity"],
        ["age", "bmi", "sex", "blood_type", "severity", "outcome"],
    ],
)
def test_select_features_and_split(
    workflow, semantic_types, expected_dtypes, selected_cols
):
    workflow.load_dataframe()

    workflow.report.prep.populate_dtypes(
        dtypes=expected_dtypes.copy(), stypes=semantic_types.copy(),
    )

    result = workflow._select_features_and_split(
        df=workflow.source, selected_cols=selected_cols,
    )

    assert workflow.selected.columns.tolist() == selected_cols
    assert workflow.train.columns.tolist() == selected_cols
    assert workflow.test.columns.tolist() == selected_cols

    assert len(workflow.train) + len(workflow.test) == len(workflow.source)

    assert set(workflow.report.prep.stypes) == set(selected_cols)
    assert set(workflow.report.prep.dtypes) == set(selected_cols)

    pd.testing.assert_frame_equal(result, workflow.train)


def test_save_prepared_data(prepared_workflow):
    workflow = prepared_workflow
    workflow.prep_train = workflow.train.copy()

    path = workflow.save_prepared_data()

    assert path.is_file()
    assert workflow.prepared_path == path
    assert workflow.report.gen.prep_path == path

    pd.testing.assert_frame_equal(
        pd.read_csv(path), workflow.prep_train.reset_index(drop=True),
    )


def test_save_prepared_data(prepared_workflow):
    workflow = prepared_workflow
    workflow.prep_train = workflow.train.copy()

    path = workflow.save_prepared_data()

    assert path.is_file()
    assert workflow.prepared_path == path
    assert workflow.report.gen.prep_path == path

    pd.testing.assert_frame_equal(
        pd.read_csv(path), workflow.prep_train.reset_index(drop=True),
    )


# ============================================================================
# Revision workflow
# ============================================================================

@pytest.mark.parametrize(
    "updates, expected",
    [
        (["update_mech"], "generator_selection"),
        (["update_params"], "parameter_revision"),
        (["update_missing"], "missing_value"),
        (
            ["update_mech", "update_missing"],
            "generator_missing_selection",
        ),
        (
            ["update_mech", "update_params"],
            "generator_parameter_selection",
        ),
        (
            ["update_params", "update_missing"],
            "parameter_missing_selection",
        ),
        (
            ["update_mech", "update_params", "update_missing"],
            "all",
        ),
    ],
)
def test_revision_scope(workflow, updates, expected):
    update_plan = dict.fromkeys(updates)

    assert workflow._revision_scope(update_plan) == expected


def test_revision_scope_empty(workflow):
    with pytest.raises(ValueError, match="No updates were selected"):
        workflow._revision_scope({})


def test_apply_parameter_revision(workflow, synthesis_request):
    workflow.request = synthesis_request

    original = workflow.request.model_copy(deep=True)

    parameters = {"epochs": 100}

    workflow._apply_revision_plan({"update_params": parameters,})

    assert workflow.request.generator.parameters == parameters

    assert workflow.request.generator.name == original.generator.name
    assert workflow.request.missing_values == original.missing_values
    assert workflow.request.sample_size == original.sample_size


def test_apply_generator_revision(
    workflow, synthesis_request, monkeypatch
):
    workflow.request = synthesis_request

    default_parameters = {"epochs": 300}

    mock_defaults = MagicMock(return_value=default_parameters)

    monkeypatch.setattr(
        "agentic_synth_data.workflow.output_default_parameters",
        mock_defaults,
    )

    workflow._apply_revision_plan({
        "update_mech": SimpleNamespace(generator_name="CTGAN"),
    })

    assert workflow.request.generator.name == "CTGAN"
    assert workflow.request.generator.parameters == default_parameters

    mock_defaults.assert_called_once_with("CTGAN")


def test_apply_generator_parameter_revision(workflow, synthesis_request, monkeypatch):
    workflow.request = synthesis_request

    monkeypatch.setattr(
        "agentic_synth_data.workflow.output_default_parameters",
        lambda name: {"epochs": 300},
    )

    workflow._apply_revision_plan({
        "update_mech": SimpleNamespace(generator_name="CTGAN"),
        "update_params": {"epochs": 100},
    })

    assert workflow.request.generator.name == "CTGAN"
    assert workflow.request.generator.parameters == {"epochs": 100}


@pytest.mark.parametrize(
    "selection",
    [
        "generator_selection",
        "parameter_revision",
        "missing_value",
        "generator_missing_selection",
        "generator_parameter_selection",
        "parameter_missing_selection",
        "all",
    ],
)
def test_reset_from_selection(prepared_workflow, datasets, tmp_path, selection):
    workflow = prepared_workflow
    _, synth = datasets

    workflow.prep_train = workflow.train.copy()
    workflow.synthetic = synth.copy()
    workflow.prepared_path = tmp_path / "prepared.csv"
    workflow.synthetic_path = tmp_path / "synthetic.csv"
    workflow.metadata_path = tmp_path / "metadata.json"

    workflow._reset_from_selection(selection)

    assert workflow.prep_train is None
    assert workflow.synthetic is None
    assert workflow.prepared_path is None
    assert workflow.synthetic_path is None
    assert workflow.metadata_path is None
    assert workflow.agent_decision is None

    # Earlier preprocessing results must be retained.
    assert not workflow.source.empty
    assert not workflow.selected.empty
    assert not workflow.train.empty
    assert not workflow.test.empty
