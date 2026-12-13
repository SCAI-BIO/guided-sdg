import pytest
from pydantic import BaseModel, RootModel, ValidationError

from agentic_synth_data import utils


class ExampleResponse(BaseModel):
    value: int


def test_parse_json_valid(mock_agent):
    result = utils.parse_json(
        '{"value": 10}', ExampleResponse, mock_agent, {}
    )

    assert result.value == 10
    mock_agent.invoke.assert_not_called()


@pytest.mark.parametrize(
    "responses, expected_calls",
    [
        (['{"value": 10}'], 1),
        (["invalid", '{"value": 10}'], 2),
    ],
)
def test_parse_json_repair(
    mock_agent, monkeypatch, responses, expected_calls
):
    responses = iter(responses)

    monkeypatch.setattr(
        utils, "extract_output", lambda _: next(responses)
    )

    result = utils.parse_json(
        "invalid", ExampleResponse, mock_agent, {}
    )

    assert result.value == 10
    assert mock_agent.invoke.call_count == expected_calls


def test_parse_json_failed_repair(mock_agent, monkeypatch):
    monkeypatch.setattr(
        utils, "extract_output", lambda _: "invalid"
    )

    with pytest.raises(ValidationError):
        utils.parse_json(
            "invalid", ExampleResponse, mock_agent, {}
        )

    assert mock_agent.invoke.call_count == 2


def test_parse_json_root(mock_agent, semantic_types):
    import json

    result = utils.parse_json(
        json.dumps(semantic_types),
        RootModel[dict[str, str]],
        mock_agent,
        {},
        root=True,
    )

    assert result == semantic_types
    mock_agent.invoke.assert_not_called()
