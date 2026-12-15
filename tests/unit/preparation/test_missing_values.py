from unittest.mock import MagicMock

from pydantic import ValidationError
import pytest

from agentic_synth_data.preparation import missing_values
from agentic_synth_data.preparation.missing_values import (
    auto_update_missing_plan, update_missing_value_choice, update_missing_value_choice_ui,
)
from agentic_synth_data.schemas.missing_values import MissingHandling, MissingRevisionOption
from agentic_synth_data.schemas.synthesis_request import (
    ImputationConfig, MissingValueConfig, SynthesisRequest,
)


@pytest.fixture
def request_config() -> SynthesisRequest:
    return SynthesisRequest(
        missing_values=MissingValueConfig(
            mode="remove",
            impute=ImputationConfig(
                method="SimpleImputer",
                categorical_strategy="most_frequent",
                numerical_strategy="mean",
            ),
        ),
    )


# ============================================================================
# auto_update_missing_plan
# ============================================================================

@pytest.mark.parametrize(
    "mode, method, cat_strategy, num_strategy",
    [
        ("impute", "SimpleImputer", "constant", "median"),
        ("remove", None, None, None),
    ],
    ids=["impute", "remove"],
)
def test_auto_update_missing_plan(
    request_config, mode, method, cat_strategy, num_strategy
):
    original = request_config.model_copy(deep=True)

    missing_plan = {
        "mode": mode,
        "imputation_method": method,
        "categorical_strategy": cat_strategy,
        "numerical_strategy": num_strategy,
    }

    result = auto_update_missing_plan(request_config, missing_plan)

    assert result.missing_values.mode == mode
    assert result.missing_values.impute.method == method
    assert result.missing_values.impute.categorical_strategy == cat_strategy
    assert result.missing_values.impute.numerical_strategy == num_strategy

    # Unrelated preferences remain unchanged.
    assert result.generator == original.generator
    assert result.sample_size == original.sample_size
    assert result.privacy == original.privacy


# ============================================================================
# update_missing_value_choice and update_missing_value_choice_ui
# ============================================================================

@pytest.mark.parametrize("interface", ["cli", "ui"])
def test_update_missing_value_choice_auto(
    monkeypatch, request, request_config, interface
):
    if interface == "cli":
        monkeypatch.setattr(
            missing_values.pyip,
            "inputMenu",
            MagicMock(return_value="auto"),
        )
        handler = update_missing_value_choice

    else:
        request.getfixturevalue("mock_ui")

        monkeypatch.setattr(
            missing_values.st,
            "selectbox",
            MagicMock(return_value="auto"),
        )
        handler = update_missing_value_choice_ui

    result = handler(request_config)

    assert result.missing_values.mode == "auto"
    assert result.missing_values.impute == ImputationConfig()


@pytest.mark.parametrize("interface", ["cli", "ui"])
@pytest.mark.parametrize(
    "cat_choice, num_choice, expected_cat, expected_num",
    [
        ("most frequent", "most frequent", "most_frequent", "most_frequent"),
        ("constant", "median", "constant", "median"),
    ],
    ids=["normalized_strategies", "unchanged_strategies"],
)
def test_update_missing_value_choice_impute(
    monkeypatch,
    request,
    request_config,
    interface,
    cat_choice,
    num_choice,
    expected_cat,
    expected_num,
):
    responses = MagicMock(
        side_effect=["impute", cat_choice, num_choice]
    )

    if interface == "cli":
        monkeypatch.setattr(
            missing_values.pyip, "inputMenu", responses
        )
        handler = update_missing_value_choice

    else:
        request.getfixturevalue("mock_ui")

        monkeypatch.setattr(
            missing_values.st, "selectbox", responses
        )
        handler = update_missing_value_choice_ui

    result = handler(request_config)

    assert result.missing_values.mode == "impute"
    assert result.missing_values.impute.method == "SimpleImputer"
    assert result.missing_values.impute.categorical_strategy == expected_cat
    assert result.missing_values.impute.numerical_strategy == expected_num


# ============================================================================
# Missing value handling schema validation
# ============================================================================

@pytest.fixture(params=[MissingHandling, MissingRevisionOption])
def missing_schema(request):
    """Provide missing value handling schemas and their required fields."""
    if request.param is MissingHandling:
        return MissingHandling, {
            "rationale": "Test missing value handling recommendation.",
        }

    return MissingRevisionOption, {
        "id": "1",
        "reason": "Test missing value revision recommendation.",
    }


def test_valid_imputation_strategies(missing_schema):
    """Verify that imputation recommendations with both strategies are accepted."""
    model_cls, required_fields = missing_schema

    result = model_cls(
        mode="impute",
        numerical_strategy="median",
        categorical_strategy="most_frequent",
        **required_fields,
    )

    assert result.mode == "impute"
    assert result.numerical_strategy == "median"
    assert result.categorical_strategy == "most_frequent"


@pytest.mark.parametrize(
    "numerical, categorical",
    [
        (None, "most_frequent"),
        ("median", None),
        (None, None),
    ],
)
def test_missing_imputation_strategies(missing_schema, numerical, categorical):
    """Verify that incomplete imputation recommendations are rejected."""
    model_cls, required_fields = missing_schema

    with pytest.raises(
        ValidationError,
        match="Both numerical_strategy and categorical_strategy",
    ):
        model_cls(
            mode="impute",
            numerical_strategy=numerical,
            categorical_strategy=categorical,
            **required_fields,
        )


def test_remove_without_imputation_strategies(missing_schema):
    """Verify that removal does not require imputation strategies."""
    model_cls, required_fields = missing_schema

    result = model_cls(
        mode="remove",
        **required_fields,
    )

    assert result.mode == "remove"
    assert result.numerical_strategy is None
    assert result.categorical_strategy is None


@pytest.mark.parametrize(
    "numerical, categorical, invalid_field",
    [
        ("invalid", "most_frequent", "numerical_strategy"),
        ("median", "invalid", "categorical_strategy"),
    ],
)
def test_invalid_imputation_strategies(
    missing_schema, numerical, categorical, invalid_field,
):
    """Verify that unsupported imputation strategies are rejected."""
    model_cls, required_fields = missing_schema

    with pytest.raises(ValidationError) as exc_info:
        model_cls(
            mode="impute",
            numerical_strategy=numerical,
            categorical_strategy=categorical,
            **required_fields,
        )

    assert any(
        error["loc"] == (invalid_field,)
        and error["type"] == "literal_error"
        for error in exc_info.value.errors()
    )
