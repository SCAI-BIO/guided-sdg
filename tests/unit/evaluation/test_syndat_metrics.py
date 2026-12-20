from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from agentic_synth_data.evaluation import syndat_metrics


@pytest.fixture
def mock_syndat(monkeypatch):
    metrics = MagicMock()
    scores = MagicMock()

    metrics.jensen_shannon_distance.return_value = {
        "age": 0.123456,
        "bmi": 0.234567,
        "sex": 0.0,
    }

    metrics.normalized_correlation_difference.return_value = 0.123456
    metrics.discriminator_auc.return_value = 0.654321

    scores.distribution.return_value = 85.0
    scores.correlation.return_value = 87.0
    scores.discrimination.return_value = 70.0

    monkeypatch.setattr(syndat_metrics.syndat, "metrics", metrics)
    monkeypatch.setattr(syndat_metrics.syndat, "scores", scores)

    return metrics, scores


# ============================================================================
# _calculate_metrics
# ============================================================================

def test_calculate_metrics(datasets, mock_syndat):
    real, synth = datasets
    metrics, scores = mock_syndat

    def fake_jsd(**kwargs):
        print("Some variables were excluded.")
        return {"age": 0.123456, "bmi": 0.234567, "sex": 0.0}

    metrics.jensen_shannon_distance.side_effect = fake_jsd

    result = syndat_metrics._calculate_metrics(real, synth)

    assert result.jsd == {
        "age": 0.1235,
        "bmi": 0.2346,
        "sex": 0.0,
        "jsd_AVERAGE": 0.1193,
    }

    assert result.norm_corr_diff == 0.1235
    assert result.discrim_auc == 0.6543

    assert result.normalized_scores.distribution == 85.0
    assert result.normalized_scores.correlation == 87.0
    assert result.normalized_scores.discrimination == 70.0

    assert "Some variables were excluded." in result.output_messages.jsd

    metrics.jensen_shannon_distance.assert_called_once_with(
        real=real, synthetic=synth
    )
    metrics.normalized_correlation_difference.assert_called_once_with(
        real=real, synthetic=synth, ignore_cat=True
    )
    metrics.discriminator_auc.assert_called_once_with(
        real=real, synthetic=synth
    )

    scores.distribution.assert_called_once_with(
        real=real, synthetic=synth
    )
    scores.correlation.assert_called_once_with(
        real=real, synthetic=synth, ignore_cat=True
    )
    scores.discrimination.assert_called_once_with(
        real=real, synthetic=synth
    )


def test_calculate_metrics_jsd_missing_values(datasets, mock_syndat):
    real, synth = datasets
    metrics, _ = mock_syndat

    metrics.jensen_shannon_distance.return_value = {
        "age": 0.2,
        "bmi": np.nan,
        "sex": 0.4,
    }

    result = syndat_metrics._calculate_metrics(real, synth)

    assert result.jsd["jsd_AVERAGE"] == pytest.approx(0.3)
    assert np.isnan(result.jsd["bmi"])


def test_calculate_metrics_insufficient_samples(datasets, mock_syndat):
    real, synth = datasets
    metrics, scores = mock_syndat

    result = syndat_metrics._calculate_metrics(
        real, synth.iloc[:1]
    )

    assert result.discrim_auc is None
    assert result.normalized_scores.discrimination is None

    metrics.discriminator_auc.assert_not_called()
    scores.discrimination.assert_not_called()


# ============================================================================
# encode_for_correlation
# ============================================================================

def test_encode_for_correlation_one_hot(datasets):
    real, synth = datasets
    columns = ["age", "bmi", "sex"]

    real_result, synth_result = syndat_metrics.encode_for_correlation(
        real[columns], synth[columns], max_features=4
    )

    expected_real = real[["age", "bmi"]].assign(
        sex_F=[1, 0, 1, 0, 1, 0],
        sex_M=[0, 1, 0, 1, 0, 1],
    )

    expected_synth = synth[["age", "bmi"]].assign(
        sex_F=[0, 1, 1, 0, 1, 0],
        sex_M=[1, 0, 0, 1, 0, 1],
    )

    pd.testing.assert_frame_equal(
        real_result.reset_index(drop=True), expected_real
    )
    pd.testing.assert_frame_equal(
        synth_result.reset_index(drop=True), expected_synth
    )


def test_encode_for_correlation_integer_fallback(datasets):
    real, synth = datasets

    real = real[["sex"]].copy()
    synth = synth[["sex"]].copy()

    real.loc[2, "sex"] = None
    synth.loc[5, "sex"] = None

    with pytest.warns(UserWarning, match="integer encoded"):
        real_result, synth_result = syndat_metrics.encode_for_correlation(
            real, synth, max_features=1
        )

    expected_real = pd.DataFrame({
        "sex": [0.0, 1.0, np.nan, 1.0, 0.0, 1.0],
    })

    expected_synth = pd.DataFrame({
        "sex": [1.0, 0.0, 0.0, 1.0, 0.0, np.nan],
    })

    pd.testing.assert_frame_equal(
        real_result.reset_index(drop=True), expected_real
    )
    pd.testing.assert_frame_equal(
        synth_result.reset_index(drop=True), expected_synth
    )


def test_encode_for_correlation_prioritizes_low_cardinality(datasets):
    real, synth = datasets
    columns = ["blood_type", "sex"]

    with pytest.warns(UserWarning, match="integer encoded"):
        real_result, synth_result = syndat_metrics.encode_for_correlation(
            real[columns], synth[columns], max_features=3
        )

    expected_columns = ["blood_type", "sex_F", "sex_M"]

    assert list(real_result.columns) == expected_columns
    assert list(synth_result.columns) == expected_columns


def test_encode_for_correlation_missing_categories():
    real = pd.DataFrame({"group": ["A", "B", "C"]})
    synth = pd.DataFrame({"group": ["A", "B", "D"]})

    with pytest.warns(UserWarning, match="Categories excluded"):
        real_result, synth_result = syndat_metrics.encode_for_correlation(
            real, synth
        )

    expected = pd.DataFrame({
        "group_A": [1, 0, 0],
        "group_B": [0, 1, 0],
    })

    pd.testing.assert_frame_equal(
        real_result.reset_index(drop=True), expected
    )
    pd.testing.assert_frame_equal(
        synth_result.reset_index(drop=True), expected
    )


def test_encode_for_correlation_selected_features(datasets):
    real, synth = datasets

    real_result, synth_result = syndat_metrics.encode_for_correlation(
        real, synth, selected=["age", "sex"]
    )

    expected_columns = ["age", "sex_F", "sex_M"]

    assert list(real_result.columns) == expected_columns
    assert list(synth_result.columns) == expected_columns


# ============================================================================
# encode_for_shap
# ============================================================================

def test_encode_for_shap(datasets):
    real, synth = datasets

    real = real[["age", "sex", "outcome"]].copy()
    synth = synth[["age", "sex", "outcome"]].copy()

    real.loc[2, "sex"] = None
    synth.loc[5, "sex"] = None

    real["Unnamed: 0"] = real.index
    synth["Unnamed: 0"] = synth.index

    real_result, synth_result = syndat_metrics.encode_for_shap(
        real, synth
    )

    expected_real = real[["age"]].assign(
        sex=[0, 1, -1, 1, 0, 1],
        outcome=[0, 1, 0, 1, 0, 1],
    )

    expected_synth = synth[["age"]].assign(
        sex=[1, 0, 0, 1, 0, -1],
        outcome=[1, 0, 0, 1, 1, 0],
    )

    pd.testing.assert_frame_equal(
        real_result.reset_index(drop=True), expected_real
    )
    pd.testing.assert_frame_equal(
        synth_result.reset_index(drop=True), expected_synth
    )


# ============================================================================
# calculate_metrics and calculate_metrics_ui
# ============================================================================

@pytest.mark.parametrize("interface", ["cli", "ui"])
def test_calculate_metrics_wrapper(
    monkeypatch, datasets, mock_syndat, interface
):
    real, synth = datasets

    expected = syndat_metrics._calculate_metrics(real, synth)

    calculate = MagicMock(return_value=expected)
    display = MagicMock()

    monkeypatch.setattr(
        syndat_metrics, "_calculate_metrics", calculate
    )
    monkeypatch.setattr(
        syndat_metrics, "display_metrics_ui", display
    )

    if interface == "cli":
        result = syndat_metrics.calculate_metrics(real, synth)

        calculate.assert_called_once_with(
            real=real, synth=synth
        )
        display.assert_not_called()

    else:
        result = syndat_metrics.calculate_metrics_ui(
            real, synth, prev_metrics=expected
        )

        calculate.assert_called_once_with(
            real=real, synth=synth, ui=True
        )
        display.assert_called_once_with(
            metrics=expected, prev_metrics=expected
        )

    assert result is expected

# ============================================================================
# _generate_plots
# ============================================================================


def test_generate_plots_dtype_compatibility(monkeypatch, tmp_path):
    real = pd.DataFrame({"age": pd.Series([25, 30, None], dtype="Int64"),})

    synth = pd.DataFrame({"age": pd.Series([26, 31, 35, 40], dtype="Int64"),})

    def mock_distributions(real, synthetic, **kwargs):
        # Integer columns must support NaN padding.
        assert real["age"].dtype == np.dtype("float64")
        assert synthetic["age"].dtype == np.dtype("float64")

        np.pad(
            real["age"].to_numpy(), (0, len(synthetic) - len(real)), constant_values=np.nan,
        )

    def mock_shap(real, synthetic, **kwargs):
        # Encoded dataframes must support numerical conversion.
        real.to_numpy().astype(float)
        synthetic.to_numpy().astype(float)

    monkeypatch.setattr(
        syndat_metrics.syndat.visualization, "plot_distributions", mock_distributions,
    )

    monkeypatch.setattr(
        syndat_metrics.syndat.visualization, "plot_shap_discrimination", mock_shap,
    )

    monkeypatch.setattr(
        syndat_metrics, "_generate_correlation_plots", lambda **kwargs: [],
    )

    syndat_metrics._generate_plots(real=real, synth=synth, output_dir=tmp_path,)
