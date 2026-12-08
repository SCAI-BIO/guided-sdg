import numpy as np
import pandas as pd
import pytest

from agentic_synth_data.preparation.load import load_df


# ============================================================================
# load_df
# ============================================================================

@pytest.mark.parametrize(
    "delimiter",
    [",", "\t", ";", "|"],
    ids=["comma", "tab", "semicolon", "pipe"],
)
def test_load_df_valid_delimiters(tmp_path, datasets, delimiter):
    real, _ = datasets

    path = tmp_path / "dataset.csv"
    real.to_csv(path, sep=delimiter, index=False)

    result = load_df(str(path))

    pd.testing.assert_frame_equal(result, real)


@pytest.mark.parametrize(
    "content",
    [
        pytest.param("", id="empty_file"),
        pytest.param("age,sex\n", id="header_only"),
        pytest.param("age,sex\n25,F", id="single_row"),
        pytest.param("age\n25\n30", id="single_column"),
        pytest.param("age:sex\n25:F\n30:M", id="unsupported_delimiter"),
    ],
)
def test_load_df_invalid_input(tmp_path, content):
    path = tmp_path / "invalid.csv"
    path.write_text(content)

    with pytest.raises(ValueError):
        load_df(str(path))


def test_load_df_nonexistent_file(tmp_path):
    path = tmp_path / "nonexistent.csv"

    with pytest.raises(FileNotFoundError):
        load_df(str(path))


def test_load_df_with_missing_values(tmp_path, datasets):
    real, _ = datasets
    real.loc[0, "bmi"] = np.nan

    path = tmp_path / "missing.csv"
    real.to_csv(path, index=False)

    pd.testing.assert_frame_equal(load_df(str(path)), real)
