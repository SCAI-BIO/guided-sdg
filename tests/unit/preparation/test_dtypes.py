from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from agentic_synth_data.preparation import dtypes
from agentic_synth_data.preparation.dtypes import (
    infer_and_convert_dtypes, infer_dtype, missing_value_precheck,
)


@pytest.fixture
def df_with_markers(datasets):
    real, _ = datasets
    real.loc[[1, 3], "age"] = -999
    real.loc[[1, 3], "sex"] = ["NA", " na "]

    return real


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


# ============================================================================
# missing_value_precheck
# NOTE: Subject to change following missing marker refactoring
# ============================================================================

def test_missing_value_precheck_no_markers(datasets):
    real, _ = datasets

    result = missing_value_precheck(real)

    assert result.detected_markers == {}
    assert result.replaced_markers == []

    pd.testing.assert_frame_equal(result.df, real)


@pytest.mark.parametrize(
    "choice, replace",
    [
        ("Replace all", True),
        ("Continue without replacement", False),
    ],
    ids=["replace", "decline"],
)
def test_missing_value_precheck(
    monkeypatch, df_with_markers, choice, replace
):
    original = df_with_markers.copy(deep=True)
    expected = original.copy()

    monkeypatch.setattr(
        dtypes.pyip, "inputMenu", MagicMock(return_value=choice)
    )

    result = missing_value_precheck(df_with_markers)

    assert result.detected_markers == {"na": 2, -999: 2}

    if replace:
        expected["age"] = expected["age"].astype(float)
        expected.loc[[1, 3], "age"] = np.nan
        expected.loc[[1, 3], "sex"] = np.nan

        assert set(result.replaced_markers) == {"na", -999}

    else:
        assert result.replaced_markers == []

    pd.testing.assert_frame_equal(result.df, expected)
    pd.testing.assert_frame_equal(df_with_markers, original)


# ============================================================================
# infer_dtype
# ============================================================================

@pytest.mark.parametrize(
    "values, expected",
    [
        pytest.param([1, 2, 3], "int64", id="integer"),
        pytest.param([1.0, 2.0, 3.0], "int64", id="whole_number_float"),
        pytest.param([1.1, 2.5, 3.0], "float64", id="fractional_float"),
        pytest.param(["F", "M", "F"], "string", id="string"),
        pytest.param([1, 2, None], "int64", id="integer_with_null"),
        pytest.param([1.5, 2.5, None], "float64", id="float_with_null"),
        pytest.param([None, np.nan, pd.NA], "string", id="all_missing"),
        pytest.param([], "string", id="empty_series"),
        pytest.param([1, 2, "unknown"], "int64", id="majority_integer"),
        pytest.param(["F", "M", 1], "string", id="majority_string"),
        pytest.param([1.5, 2.5, "unknown"], "float64", id="majority_float"),
        pytest.param(["1", "2", "3"], "string", id="numeric_strings"),
        pytest.param([True, False, True], "string", id="boolean_fallback"),
    ],
)
def test_infer_dtype(values, expected):
    assert infer_dtype(pd.Series(values, dtype="object")) == expected


# ============================================================================
# infer_and_convert_dtypes
# NOTE: Extend tests after implementing conversion warnings.
# ============================================================================

def test_infer_and_convert_dtypes(datasets, expected_dtypes):
    real, _ = datasets

    # Verify that integer conversion preserves missing values.
    real.loc[0, "age"] = np.nan

    original = real.copy(deep=True)
    expected = real.astype(expected_dtypes)

    result = infer_and_convert_dtypes(real)

    pd.testing.assert_frame_equal(result, expected)
    pd.testing.assert_frame_equal(real, original)

    assert result is not real


# ============================================================================
# handle_dtypes and handle_dtypes_ui
# ============================================================================

@pytest.mark.parametrize("interface", ["cli", "ui"])
def test_handle_dtypes_accept_inference(
    monkeypatch, request, datasets, expected_dtypes, interface
):
    real, _ = datasets
    expected = real.astype(expected_dtypes)

    convert = MagicMock(return_value=expected.copy())

    monkeypatch.setattr(
        dtypes, "infer_and_convert_dtypes", convert
    )

    if interface == "cli":
        monkeypatch.setattr(
            dtypes.pyip, "inputYesNo", MagicMock(return_value="yes")
        )
        handler = dtypes.handle_dtypes

    else:
        request.getfixturevalue("mock_ui")

        monkeypatch.setattr(
            dtypes.st, "selectbox", MagicMock(return_value="yes")
        )
        monkeypatch.setattr(dtypes, "df_formatter_st", MagicMock())

        handler = dtypes.handle_dtypes_ui

    result, dtype_map = handler(real)

    pd.testing.assert_frame_equal(result, expected)
    assert dtype_map == expected_dtypes


@pytest.mark.parametrize(
    "choice, expected_dtype",
    [
        ("Integer", "int64"),
        ("Float", "float64"),
        ("String", "string"),
    ],
    ids=["integer", "float", "string"],
)
def test_handle_dtypes_manual_correction(
    monkeypatch, datasets, choice, expected_dtype
):
    real, _ = datasets
    df = real[["age"]].copy()

    # Start with a different dtype from the intended correction.
    initial_dtype = "Int64" if choice == "String" else "string"
    df["age"] = df["age"].astype(initial_dtype)

    expected = df.astype({"age": expected_dtype})

    monkeypatch.setattr(
        dtypes.pyip, "inputYesNo", MagicMock(return_value="no")
    )
    monkeypatch.setattr(
        dtypes.pyip,
        "inputMenu",
        MagicMock(side_effect=["age", choice, "Exit"]),
    )

    result, dtype_map = dtypes.handle_dtypes(df)

    pd.testing.assert_frame_equal(result, expected)
    assert dtype_map == {"age": expected_dtype}
