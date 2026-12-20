from unittest.mock import MagicMock

import pandas as pd
from pandas.api.types import is_integer_dtype, is_float_dtype, is_object_dtype
import pytest
from pydantic import ValidationError

from agentic_synth_data.preparation import stypes
from agentic_synth_data.preparation.stypes import (
    STypeInference, semantic_type_profile, prepare_for_syndat, handle_semantic_types, 
    handle_semantic_types_ui,
)


@pytest.fixture
def mock_stypes_ui(monkeypatch, mock_ui):
    monkeypatch.setattr(stypes, "info_helper_message", MagicMock())
    monkeypatch.setattr(stypes, "df_formatter_st", MagicMock())

    return mock_ui


# ============================================================================
# semantic_type_profile
# ============================================================================

def test_semantic_type_profile(datasets):
    real, _ = datasets
    result = semantic_type_profile(real)

    assert set(result) == set(real.columns)

    for col in real.columns:
        assert result[col]["dtype"] == str(real[col].dtype)

    assert result["age"]["n_unique"] == 6
    assert result["sex"]["n_unique"] == 2
    assert result["sex"]["unique_values"] == {"F": 3, "M": 3}

    assert result["blood_type"]["n_unique"] == 4
    assert result["blood_type"]["unique_values"] == {
        "A": 2, "B": 2, "AB": 1, "O": 1,
    }


def test_semantic_type_profile_missing_values(datasets):
    real, _ = datasets

    real["age"] = real["age"].astype("Int64")
    real.loc[[0, 1], "age"] = pd.NA

    result = semantic_type_profile(real)["age"]

    assert result["dtype"] == "Int64"
    assert result["n_unique"] == 5
    assert result["unique_values"][pd.NA] == 2


# ============================================================================
# STypeInference
# ============================================================================

def test_stype_inference_valid(semantic_types):
    result = STypeInference.model_validate(semantic_types)

    assert result.root == semantic_types


def test_stype_inference_invalid(semantic_types):
    semantic_types["age"] = "Unknown"

    with pytest.raises(ValidationError):
        STypeInference.model_validate(semantic_types)


# ============================================================================
# prepare_for_syndat
# ============================================================================

def test_prepare_for_syndat(datasets, semantic_types, expected_dtypes):
    real, synth = datasets

    # Introduce storage types requiring numerical conversion.
    real["age"] = real["age"].astype(str)
    synth["bmi"] = synth["bmi"].astype(str)

    # Introduce a missing categorical value.
    real.loc[0, "sex"] = None

    # Introduce a different synthetic column order and an extra feature.
    synth = synth[synth.columns[::-1]].copy()
    synth["extra"] = 1

    original_real = real.copy(deep=True)
    original_synth = synth.copy(deep=True)

    real_result, synth_result = prepare_for_syndat(
        real, synth, semantic_types
    )

    # Check column alignment and removal of extra features.
    assert list(real_result.columns) == list(real.columns)
    assert list(synth_result.columns) == list(real.columns)

    # Check numerical and categorical storage types.
    for df in (real_result, synth_result):
        assert is_integer_dtype(df["age"])
        assert is_float_dtype(df["bmi"])

        for col in ["sex", "blood_type", "severity", "outcome"]:
            assert is_object_dtype(df[col])

    # Check numerical and categorical conversion.
    assert real_result["age"].tolist() == [20, 30, 40, 50, 60, 70]

    assert synth_result["bmi"].tolist() == [
        22.1, 24.8, 27.9, 26.8, 29.5, 28.0,
    ]

    assert real_result["outcome"].tolist() == [
        "True", "False", "True", "False", "True", "False",
    ]

    assert pd.isna(real_result.loc[0, "sex"])
    assert real_result["severity"].tolist() == real["severity"].tolist()

    # Check that observations and original inputs are preserved.
    assert len(real_result) == len(real)
    assert len(synth_result) == len(synth)

    pd.testing.assert_frame_equal(real, original_real)
    pd.testing.assert_frame_equal(synth, original_synth)


def test_prepare_for_syndat_missing_column(datasets, semantic_types):
    real, synth = datasets
    synth = synth.drop(columns=["sex"])

    with pytest.raises(KeyError):
        prepare_for_syndat(real, synth, semantic_types)


def test_prepare_for_syndat_numeric_categories():
    real = pd.DataFrame({
        "thal": pd.Series([3, 7, 6, None], dtype="Int64"), "code": ["01", "1", "02", "2"],
    })

    synth = pd.DataFrame({"thal": ["3.0", "7.0", "7.0", None], "code": ["01", "1", "02", "2"],})

    stypes = {"thal": "Categorical", "code": "Categorical",}

    real_original = real.copy(deep=True)
    synth_original = synth.copy(deep=True)

    real_result, synth_result = prepare_for_syndat(real, synth, stypes)

    # Equivalent numerical categories have consistent representations.
    assert real_result["thal"].dropna().tolist() == ["3", "7", "6"]
    assert synth_result["thal"].dropna().tolist() == ["3", "7", "7"]

    # Missing values are preserved.
    assert real_result["thal"].isna().sum() == 1
    assert synth_result["thal"].isna().sum() == 1

    # Textual categories remain unchanged.
    assert real_result["code"].tolist() == real["code"].tolist()
    assert synth_result["code"].tolist() == synth["code"].tolist()

    # Original dataframes remain unchanged.
    pd.testing.assert_frame_equal(real, real_original)
    pd.testing.assert_frame_equal(synth, synth_original)


# ============================================================================
# handle_semantic_types and handle_semantic_types_ui
# ============================================================================

@pytest.mark.parametrize("interface", ["cli", "ui"])
def test_handle_semantic_types_accept_inference(
    monkeypatch,
    request,
    datasets,
    semantic_types,
    mock_agent,
    mock_invoke_agent,
    interface,
):
    real, _ = datasets
    invoke = mock_invoke_agent(stypes, semantic_types.copy())

    if interface == "cli":
        monkeypatch.setattr(
            stypes.pyip, "inputYesNo", MagicMock(return_value="yes")
        )
        handler = handle_semantic_types

    else:
        state = request.getfixturevalue("mock_stypes_ui")

        monkeypatch.setattr(
            stypes.st, "selectbox", MagicMock(return_value="yes")
        )
        handler = handle_semantic_types_ui

    result = handler(real, agent=mock_agent, config={})

    assert result == semantic_types
    invoke.assert_called_once()

    if interface == "ui":
        assert state["semantic_types_complete"] is True
        assert state["semantic_types"] == semantic_types


def test_handle_semantic_types_manual_correction(
    monkeypatch,
    datasets,
    semantic_types,
    mock_agent,
    mock_invoke_agent,
):
    real, _ = datasets

    mock_invoke_agent(stypes, semantic_types.copy())

    monkeypatch.setattr(
        stypes.pyip, "inputYesNo", MagicMock(return_value="no")
    )
    monkeypatch.setattr(
        stypes.pyip,
        "inputMenu",
        MagicMock(side_effect=["outcome", "Categorical", "Exit"]),
    )

    result = handle_semantic_types(
        real, agent=mock_agent, config={}
    )

    assert result == {**semantic_types, "outcome": "Categorical"}


def test_handle_semantic_types_ui_cached_result(
    datasets,
    semantic_types,
    mock_agent,
    mock_stypes_ui,
    mock_invoke_agent,
):
    real, _ = datasets
    corrected = {**semantic_types, "outcome": "Categorical"}

    mock_stypes_ui.update({
        "semantic_types_inference": semantic_types.copy(),
        "semantic_types": corrected.copy(),
        "semantic_types_complete": True,
    })

    invoke = mock_invoke_agent(stypes, semantic_types.copy())

    result = handle_semantic_types_ui(
        real, agent=mock_agent, config={}
    )

    assert result == corrected
    assert result is not mock_stypes_ui["semantic_types"]

    invoke.assert_not_called()
