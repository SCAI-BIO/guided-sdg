from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import warnings

from decimal import Decimal, InvalidOperation
from IPython.display import Image, display
import numpy as np
import pandas as pd
import streamlit as st
import syndat

from agentic_synth_data.ui.helpers import CapturedOutput, StreamlitOutput
from agentic_synth_data.schemas.syndat import SyndatMetrics, SyndatOutputs, SyndatScores
from agentic_synth_data.utils import (
    OUTPUT_DIR, calculate_delta, df_formatter_st, display_delta_caption,
)


def normalize_numeric_category(value):
    """Standardize numerically equivalent categorical values."""
    if pd.isna(value):
        return np.nan

    try:
        return str(Decimal(str(value)).normalize())

    except InvalidOperation:
        return str(value)


# ============================================================================
# SYNDAT metric calculation
# ============================================================================

def _calculate_metrics(
    real: pd.DataFrame, synth: pd.DataFrame, ui: bool = False,
) -> SyndatMetrics:
    """Calculate and round Syndat metrics for evaluation of the synthetic data compared to the
    original dataframe (optionally, with missing value markers removed).

    Calculates metrics:
    - Jensen-Shannon Distance
    - Normalized Correlation Difference
    - Discriminator AUC

    Args:
        real (pd.DataFrame): The original (data_path) dataframe or the original dataframe with 
            missing value markers replaced with nan (norm_na_df).
        synth (pd.DataFrame): The synthetically generated dataframe.
        ui (bool): Whether the metrics are calculated for the UI or CLI. Defaults to False (CLI).

    Returns:
        SyndatMetrics: Calculated metrics and captured output messages.
    """
    if ui:
        jsd_output = StreamlitOutput(live=False)
        norm_corr_diff_output = StreamlitOutput(live=False)
        discrim_auc_output = StreamlitOutput(live=False)

    else:
        jsd_output = CapturedOutput()
        norm_corr_diff_output = CapturedOutput()
        discrim_auc_output = CapturedOutput()

    # Jensen-Shannon Distances:
    with redirect_stdout(jsd_output), redirect_stderr(jsd_output):
        jsd_results = syndat.metrics.jensen_shannon_distance(real=real, synthetic=synth)

    distribution_score = syndat.scores.distribution(real=real, synthetic=synth)

    jsd_results["jsd_AVERAGE"] = float(
        np.nanmean(list(jsd_results.values()))
    ) # In case column to nan

    jsd_results = {
        col: round(float(jsd_score), 4)
        for col, jsd_score in jsd_results.items()
    }

    # Normalized correlation difference:
    with redirect_stdout(norm_corr_diff_output), redirect_stderr(norm_corr_diff_output):
        norm_corr_diff = syndat.metrics.normalized_correlation_difference(
            real=real, synthetic=synth, ignore_cat=True,
        )

    correlation_score = syndat.scores.correlation(real=real, synthetic=synth, ignore_cat=True,)

    norm_corr_diff = round(norm_corr_diff, 4)

    # Discriminator AUC:
    discrim_auc = None
    discrimination_score = None

    if len(synth) >= 2:
        with redirect_stdout(discrim_auc_output), redirect_stderr(discrim_auc_output):
            discrim_auc = syndat.metrics.discriminator_auc(real=real, synthetic=synth,)

        discrimination_score = syndat.scores.discrimination(real=real, synthetic=synth,)

        discrim_auc = round(discrim_auc, 4)

    return SyndatMetrics(
        jsd=jsd_results,
        norm_corr_diff=norm_corr_diff,
        discrim_auc=discrim_auc,
        normalized_scores=SyndatScores(
            distribution=distribution_score,
            correlation=correlation_score,
            discrimination=discrimination_score,
        ),
        output_messages=SyndatOutputs(
            jsd=jsd_output.buffer or None,
            norm_corr_diff=norm_corr_diff_output.buffer or None,
            discrim_auc=discrim_auc_output.buffer or None,
        ),
    )


# ============================================================================
# SYNDAT metric display (CLI and UI)
# ============================================================================

def calculate_metrics(real: pd.DataFrame, synth: pd.DataFrame,) -> SyndatMetrics:
    """Calculate and display Syndat metrics.

    Calculates metrics:
    - Jensen-Shannon Distance
    - Normalized Correlation Difference
    - Discriminator AUC

    Args:
        real (pd.DataFrame): The original (data_path) dataframe or the original dataframe with 
            missing value markers replaced with nan (norm_na_df).
        synth (pd.DataFrame): The synthetically generated dataframe.

    Returns:
        SyndatMetrics: Calculated metrics and captured output messages.
    """
    metrics = _calculate_metrics(real=real, synth=synth)

    # Jensen-Shannon Distances:
    if metrics.jsd is not None:
        for col, score in metrics.jsd.items():
            print(col, score)

    # Normalized correlation difference:
    print(f"\nNormalized correlation difference: {metrics.norm_corr_diff}")

    # Discriminator AUC:
    if metrics.discrim_auc is None:
        print("Discriminator AUC cannot be calculated with fewer than 2 synthetic samples.")

    else:
        print(f"\nDiscriminator AUC: {metrics.discrim_auc}")

    return metrics


def calculate_metrics_ui(
    real: pd.DataFrame, synth: pd.DataFrame, prev_metrics: SyndatMetrics | None = None,
) -> SyndatMetrics:
    """Calculate and display Syndat metrics (UI).

    Calculates metrics:
    - Jensen-Shannon Distance
    - Normalized Correlation Difference
    - Discriminator AUC

    Args:
        real (pd.DataFrame): The original (data_path) dataframe or the original dataframe with 
            missing value markers replaced with nan (norm_na_df).
        synth (pd.DataFrame): The synthetically generated dataframe.

    Returns:
        SyndatMetrics: Calculated metrics and captured output messages.
    """
    metrics = _calculate_metrics(real=real, synth=synth, ui=True,)
    display_metrics_ui(metrics=metrics, prev_metrics=prev_metrics,)
    return metrics


def display_metrics_ui(metrics: SyndatMetrics, prev_metrics: SyndatMetrics | None = None,) -> None:
    """Display Syndat metrics (UI).

    Args:
        metrics (SyndatMetrics): Calculated metrics and captured output messages.
    """
    st.subheader("Fidelity metrics")
    st.write(
        "The synthetic dataset should preserve the statistical properties of the original "
        "dataset. Scores are normalized from 0 to 100, with higher values indicating "
        "better fidelity. We record the following metrics from Syndat to assess the dataset's "
        "fidelity."
    )

    normalized_metrics = [
        (
            "distribution",
            "jsd",
            "Measures how closely the statistical distributions of individual features in the "
            "synthetic dataset match those in the original dataset. Higher scores indicate "
            "greater distributional similarity.",
            "Some variables may have been excluded during computation.",
        ),
        (
            "correlation",
            "norm_corr_diff",
            "Measures how well the synthetic dataset preserves the relationships between "
            "features in the original dataset. Higher scores indicate better preservation "
            "of the original correlation structure.",
            "Click to view output while calculating correlation score.",
        ),
        (
            "discrimination",
            "discrim_auc",
            "Measures how difficult it is for a classifier to distinguish between real and "
            "synthetic records. Higher scores indicate that the datasets are more difficult "
            "to distinguish.",
            "Click to view output while calculating discrimination score.",
        ),
    ]

    for metric, output, description, warning_message in normalized_metrics:
        value = getattr(metrics.normalized_scores, metric)
        prev_value = (
            getattr(prev_metrics.normalized_scores, metric)
            if prev_metrics is not None else None
        )

        st.write(f"#### {metric.capitalize()}:")

        st.write(description)

        st.metric(
            label=f"**{metric.capitalize()}**",
            # NOTE: Update once Syndat has been corrected (remove `round()`)
            value=(
                f"{round(value)} out of 100" if value is not None and pd.notna(value) else "N/A"
            ),
            delta=calculate_delta(current=value, previous=prev_value, decimals=0,)
            if value is not None and pd.notna(value) else None,
        )

        if prev_metrics is not None:
            st.caption("Changes in normalized scores compared to the previous version.")

        warning = getattr(metrics.output_messages, output)

        if warning:
            with st.expander(
                f":orange-background[:orange[:material/error: **UserWarning:**]] {warning_message}"
            ):
                st.warning(warning)

        st.divider()

    with st.expander("**Click to view detailed evaluation metrics**"):
        st.write(
            "The synthetic data should resemble the original dataset. We record the following "
            "metrics from Syndat to determine the dataset's fidelity:\n"
            "- Jensen-Shannon Distance\n"
            "- Normalized correlation difference\n"
            "- Discriminator AUC\n\n"
            "All of these metrics output a value between 0 and 1."
        )

        # Jensen-Shannon Distances:
        if metrics.jsd is not None:
            st.write("#### Jensen-Shannon Distance:")
            st.write(
                "Jensen-Shannon Distance (JSD) quantifies the statistical distributions of each "
                "variable across your real and the synthetic dataset. A value that is closer to 0 "
                "indicates that the statistical distributions identically match the real and "
                "synthetic datasets, which is favorable."
            )

            jsd_table = pd.DataFrame({
                "Column": metrics.jsd.keys(),
                "JSD": metrics.jsd.values(),
            })

            jsd_table["Status"] = jsd_table["JSD"].apply(
                lambda x: "High" if x > 0.5
                else "Low" if x <= 0.1
                else "Moderate"
            )

            styled_jsd_table = (
                jsd_table.style
                .map(lambda value: style_status(str(value)), subset=["Status"])
                .format({"JSD": "{:.4f}"})
            )

            df_formatter_st(styled_jsd_table)

            prev_jsd = (
                prev_metrics.jsd.get("jsd_AVERAGE")
                if prev_metrics is not None and prev_metrics.jsd is not None
                else None
            )

            st.metric(
                label="**Average Jensen-Shannon Distance**",
                value=metrics.jsd["jsd_AVERAGE"],
                delta=calculate_delta(
                    current=metrics.jsd["jsd_AVERAGE"],
                    previous=prev_jsd,
                ),
                delta_color="inverse",
            )

            display_delta_caption(previous_value=prev_jsd)

            if metrics.output_messages.jsd:
                with st.expander(
                    ":orange-background[:orange[:material/error: **UserWarning:**]] Some variables "
                    "may have been excluded during computation."
                ):
                    st.warning(metrics.output_messages.jsd)

            st.divider()

        # Normalized correlation difference:
        st.write("#### Normalized correlation difference:")
        st.write(
            "Normalized correlation difference calculates the correlation similarity between real "
            "and synthetic datasets and compares their correlation matrices. A value closer to 0 "
            "indicates that the synthetic dataset has greater preservation of the original "
            "correlation structure\n- Note: It is possible for the norm to exceed 1 when one "
            "dataset's correlations is positive and the other negative."
        )

        prev_norm_corr_diff = prev_metrics.norm_corr_diff if prev_metrics is not None else None

        st.metric(
            label="**Normalized correlation difference**",
            value=metrics.norm_corr_diff,
            delta=calculate_delta(
                current=metrics.norm_corr_diff,
                previous=prev_norm_corr_diff,
            ),
            delta_color="inverse",
        )

        display_delta_caption(previous_value=prev_norm_corr_diff)

        if metrics.output_messages.norm_corr_diff:
            with st.expander(
                ":orange-background[:orange[:material/error: **UserWarning:**]] Click to view "
                "output while calculating normalized correlation difference."
            ):
                st.warning(metrics.output_messages.norm_corr_diff)

        st.divider()

        # Discriminator AUC:
        if metrics.discrim_auc is None:
            st.warning(
                "**Warning:** Discriminator AUC cannot be calculated with fewer "
                "than 2 synthetic samples."
            )

        else:
            st.write("#### Discriminator AUC:")
            st.write(
                "Discriminator Area Under the Curve (AUC) is a value between 0 and 1. An AUC near "
                "0.5 is preferable, whereas one near 1 indicates that real and synthetic datasets "
                "are easy to distinguish between."
            )

            prev_discrim_auc = prev_metrics.discrim_auc if prev_metrics is not None else None

            st.metric(
                label="**Discriminator AUC**",
                value=metrics.discrim_auc,
                delta=calculate_delta(
                    current=metrics.discrim_auc,
                    previous=prev_discrim_auc,
                ),
                delta_color="inverse",
            )

            display_delta_caption(previous_value=prev_discrim_auc)

            if metrics.output_messages.discrim_auc:
                with st.expander(
                    ":orange-background[:orange[:material/error: **UserWarning:**]] Click to view "
                    "output while calculating discriminator AUC."
                ):
                    st.warning(metrics.output_messages.discrim_auc)


# ============================================================================
# Plot data preparation
# ============================================================================


def warn_correlation_encoding(
    integer_encoded: list[str], one_hot_cols: list[str], missing_categories: dict,
) -> None:
    """Warn about categorical encoding limitations in correlation plots. Warnings are issued when:
    1. Categorical features are encoded as integers due to insufficient space (maximum feature count
        would be exceeded by the addition of all categories as features).
    2. Categories present in only one dataset are excluded from the correlation heatmaps when their
        features are one-hot encoded.

    Args:
        integer_encoded (list[str]): Categorical features encoded as integers instead of one-hot
            encoded.
        one_hot_cols (list[str]): Categorical features selected for one-hot encoding.
        missing_categories (dict): Categories present exclusively in the real or synthetic dataset,
            grouped by feature.
    """
    # Warn about categorical features that could not be one-hot encoded
    if integer_encoded:
        warnings.warn(
            "The following categorical features were integer encoded instead of one-hot "
            f"encoded: {', '.join(integer_encoded)}",
            UserWarning,
            stacklevel=2,
        )

    # Warn about categories absent from either dataset
    warnings_list = []

    for feature, missing in missing_categories.items():
        if feature not in one_hot_cols:
            continue

        details = []

        if missing["real_only"]:
            details.append(
                f"{', '.join(map(str, missing['real_only']))} (absent from synthetic)"
            )

        if missing["synthetic_only"]:
            details.append(f"{', '.join(map(str, missing['synthetic_only']))} (absent from real)")

        if details:
            warnings_list.append(f"  - {feature}: {'; '.join(details)}")

    if warnings_list:
        warnings.warn(
            "Categories excluded from correlation heatmaps because they were absent "
            "from one dataset:\n" + "\n".join(warnings_list),
            UserWarning,
            stacklevel=2,
        )


def encode_for_correlation(
    real: pd.DataFrame,
    synth: pd.DataFrame,
    selected: list[str] | None = None,
    max_features: int = 200,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode categorical features in real and synthetic datasets for correlation analysis. 
    Preserve all original features in the datasets and prioritize lower cardinality categorical
    features for one-hot encoding when the number of total features does not exceed the maximum
    number of features. Remaining categorical features are encoded as integers.

    Args:
        real (pd.DataFrame): Original dataset.
        synthetic (pd.DataFrame): Synthetic dataset.
        selected (dict[str, str] | None, optional): Optional list of features to specifically view.
            Defaults to None.
        max_features (int, optional): The maximum number of features in the dataset. Defaults to 
            200.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Encoded real and synthetic datasets.
    """
    if selected is None:
        selected = real.columns.tolist()

    columns = [col for col in selected if col in real.columns and col in synth.columns]

    if not columns:
        raise ValueError("No features selected for correlation analysis.")

    combined = pd.concat([real[columns], synth[columns]], ignore_index=True,)

    categorical = [
        col for col in columns
        #if real[col].dtype == str or real[col].dtype == object # NOTE: There was an error due to dtype mismatch
        if (
            pd.api.types.is_bool_dtype(real[col]) or
            pd.api.types.is_bool_dtype(synth[col]) or not
            pd.api.types.is_numeric_dtype(real[col]) or not
            pd.api.types.is_numeric_dtype(synth[col])
        )
    ]

    # Identify categories not represented in both datasets (identified for removal)
    missing_categories = {}

    for col in categorical:
        real_values = set(real[col].dropna().unique())
        synth_values = set(synth[col].dropna().unique())

        real_only = real_values - synth_values
        synth_only = synth_values - real_values

        if real_only or synth_only:
            missing_categories[col] = {
                "real_only": sorted(real_only, key=str),
                "synthetic_only": sorted(synth_only, key=str),
            }

    remaining = max(0, max_features - len(columns))

    # Prioritize lower cardinality categorical features for one-hot encoding
    one_hot_cols = []

    if remaining > 0:
        categorical.sort(key=lambda col: combined[col].nunique(dropna=True))

        for col in categorical:
            cardinality = combined[col].nunique(dropna=True)
            additional = cardinality - 1

            if 0 < additional <= remaining:
                one_hot_cols.append(col)
                remaining -= additional

    excluded = [col for col in categorical if col not in one_hot_cols]

    for col in excluded:
        codes = pd.factorize(combined[col])[0]
        # NOTE: maybe include a check for if -1 already exists (unlikely, but could happen)
        combined[col] = pd.Series(codes, index=combined.index).replace(-1, np.nan)

    # One-hot encode selected categorical features
    encoded = pd.get_dummies(combined, columns=one_hot_cols, dtype=int,)

    # Remove one-hot columns for categories missing from either real or synthetic datasets
    drop_cols = [
        f"{col}_{category}"
        for col in one_hot_cols
        for categories in missing_categories.get(col, {}).values()
        for category in categories
    ]

    encoded = encoded.drop(columns=drop_cols, errors="ignore")

    warn_correlation_encoding(
        integer_encoded=excluded, one_hot_cols=one_hot_cols, missing_categories=missing_categories,
    )

    return encoded.iloc[:len(real)].copy(), encoded.iloc[len(real):].copy()


def encode_for_shap(real: pd.DataFrame, synth: pd.DataFrame,) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Encode categorical features numerically for SHAP discrimination analysis.

    Args:
        real (pd.DataFrame): Original dataset, optionally with missing value
            markers replaced by NaN.
        synth (pd.DataFrame): The synthetically generated dataframe.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]: Encoded real and synthetic datasets with consistent
            categorical representations.
    """
    n_real = len(real)
    combined = pd.concat([real, synth], ignore_index=True,)
    combined = combined.loc[:, ~combined.columns.str.startswith("Unnamed:")]

    categorical_cols = combined.select_dtypes(
        include=["object", "string", "category", "bool",]
    ).columns

    for col in categorical_cols:
        combined[col], _ = pd.factorize(combined[col])

    return (combined.iloc[:n_real], combined.iloc[n_real:],)


# ============================================================================
# Plot generation
# ============================================================================

def _generate_plots(
    real: pd.DataFrame, synth: pd.DataFrame, output_dir: Path,
) -> dict[str, list[Path]]:
    """Generate distribution, correlation, and SHAP plots.

    Args:
        real (pd.DataFrame): The original (data_path) dataframe or the original dataframe with 
                                missing value markers replaced with nan (norm_na_df).
        synth (pd.DataFrame): The synthetically generated dataframe.
        output_dir (Path): Directory for storing generated plots.

    Returns:
        dict[str, list[Path]]: Paths to generated plot images grouped by plot type.
    """
    distribution_dir = output_dir / "distributions"
    correlation_dir = output_dir / "correlations"
    shap_dir = output_dir / "shap"

    for directory in [distribution_dir, correlation_dir, shap_dir]:
        directory.mkdir(parents=True, exist_ok=True)

    # Distribution plots
    # Convert integer columns to floats to allow NaN padding in Syndat.
    real_dist = real.copy()
    synth_dist = synth.copy()

    for df in (real_dist, synth_dist):
        integer_cols = df.select_dtypes(include="integer").columns
        df[integer_cols] = df[integer_cols].astype("float64")

    syndat.visualization.plot_distributions(
        real=real_dist,
        synthetic=synth_dist,
        store_destination=str(distribution_dir),
    )

    # Correlation plots
    correlation_paths = _generate_correlation_plots(
        real=real, synth=synth, output_dir=correlation_dir,
    )

    # SHAP discrimination plot
    real_shap, syn_shap = encode_for_shap(real, synth)

    # Replace pd.NA with np.nan and ensure numerical compatibility.
    real_shap = real_shap.astype(object).where(real_shap.notna(), np.nan).astype("float64")
    syn_shap = syn_shap.astype(object).where(syn_shap.notna(), np.nan).astype("float64")

    shap_path = shap_dir / "shap_discrimination.png"

    syndat.visualization.plot_shap_discrimination(
        real=real_shap, synthetic=syn_shap, save_path=str(shap_path),
    )

    return {
        "distributions": sorted(distribution_dir.glob("*.png")),
        "correlations": correlation_paths,
        "shap": sorted(shap_dir.glob("*.png")),
    }


def _generate_correlation_plots(real, synth, output_dir: Path, selected: list[str] | None = None):
    """Generate correlation heatmaps for selected real and synthetic data features.

    Args:
        real (pd.DataFrame): The original dataset.
        synth (pd.DataFrame): The synthetically generated dataset.
        output_dir (Path): Directory for storing generated correlation plots.
        selected (list[str] | None, optional): Features to include in the correlation analysis.
            Defaults to None for selection of all shared features.

    Returns:
        list[Path]: Paths to the generated correlation plot images.
    """
    output_dir.mkdir(parents=True, exist_ok=True)

    real_corr, synth_corr = encode_for_correlation(real=real, synth=synth, selected=selected,)

    syndat.visualization.plot_correlations(
        real=real_corr, synthetic=synth_corr, store_destination=str(output_dir),
    )

    return sorted(output_dir.glob("*.png"))


# ============================================================================
# Plot display helpers (UI)
# ============================================================================

def style_status(value: str) -> str:
    """Attribute cell status marker for metric color coding based on determined status. 

    Args:
        value (str): Metric status.

    Returns:
        str: Color specifications for the given metric.
    """
    if value == "High":
        return "background-color:#fee2e2; color:#991b1b; font-weight:600;"

    if value == "Moderate":
        return "background-color:#fef3c7; color:#92400e; font-weight:600;"

    if value in ("Low", "Negligible"):
        return "background-color:#dcfce7; color:#166534; font-weight:600;"

    if value in ("Unreliable", "Failed"):
        return "background-color:#e5e7eb; color:#374151; font-weight:600;"

    return ""


def _cache_pngs(paths: list[Path]) -> list[dict]:
    """Load PNG files from a directory into memory

    Args:
        paths (Path): Directory containing PNG files.

    Returns:
        list[dict]: Cached PNG data and filenames.
    """
    return [
        {"name": path.name, "data": path.read_bytes()} for path in paths
    ]


@st.fragment
def plot_viewer(images, plot_type: str, version_id: int, show_filename: bool = False,) -> None:
    """Display plot images with previous and next navigation controls.

    Args:
        images (_type_): Cached plot images to display.
        plot_type (str): Plot type used to distinguish session-state and widget keys.
        version_id (int): Denotes the version of the workflow attempt.
        show_filename (bool): Whether filename should be displayed. Defaults to False.
    """
    index_key = f"{plot_type}_figure_idx_{version_id}"

    if index_key not in st.session_state:
        st.session_state[index_key] = 0

    st.session_state[index_key] = min(
        st.session_state[index_key],
        len(images) - 1,
    )

    idx = st.session_state[index_key]

    col_prev, col_count, col_next = st.columns([1, 8, 1])

    with col_prev:
        if st.button(
            "←",
            disabled=idx == 0,
            key=f"previous_{plot_type}_{version_id}",
        ):
            st.session_state[index_key] -= 1
            st.rerun(scope="fragment")

    with col_count:
        st.markdown(
            f"<div style='text-align:center'>{idx + 1} / {len(images)}</div>",
            unsafe_allow_html=True,
        )

    with col_next:
        if st.button(
            "→",
            disabled=idx == len(images) - 1,
            key=f"next_{plot_type}_{version_id}",
        ):
            st.session_state[index_key] += 1
            st.rerun(scope="fragment")

    idx = st.session_state[index_key]
    if show_filename:
        st.caption(Path(images[idx]["name"]).name)

    with st.container(horizontal=True, horizontal_alignment="center"):
        st.image(images[idx]["data"])


# ============================================================================
# Plot generation and display (CLI and UI)
# ============================================================================

def generate_plots(
    real: pd.DataFrame, synth: pd.DataFrame, version_id: int,
) -> dict[str, list[Path]]:
    """Plot feature distributions and store files.

    Args:
        real (pd.DataFrame): The original (data_path) dataframe or the original dataframe with 
            missing value markers replaced with nan (norm_na_df).
        synth (pd.DataFrame): The synthetically generated dataframe.
        version_id (int): Denotes the version of the workflow attempt.

    Returns:
        dict[str, list[Path]]: JSD plot images.
    """
    output_dir = OUTPUT_DIR / f"version_{version_id}" / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    plot_paths = _generate_plots(real=real, synth=synth, output_dir=output_dir,)

    for plot_type, paths in plot_paths.items():
        if paths:
            print(f"\n{plot_type.capitalize()} plot: {paths[0].name}")
            display(Image(filename=str(paths[0])))

        print(f"🠊 {plot_type.capitalize()} plots saved to: {output_dir / plot_type}")

    return plot_paths


def generate_plots_ui(
    real: pd.DataFrame, synth: pd.DataFrame, version_id: int,
) -> dict[str, list[Path]]:
    """Generate and cache plot paths for a workflow version (UI).

    Args:
        real (pd.DataFrame): The original dataframe with missing markers handled and
            features selected.
        synth (pd.DataFrame): The synthetically generated dataframe.
        version_id (int): Denotes the version of the workflow attempt.

    Returns:
        dict[str, list[Path]]: Plot images grouped by plot type.
    """
    output_dir = OUTPUT_DIR / f"version_{version_id}" / "plots"
    output_dir.mkdir(parents=True, exist_ok=True)

    paths_key = f"plot_paths_{version_id}"

    if paths_key not in st.session_state:
        st.session_state[paths_key] = _generate_plots(
            real=real, synth=synth, output_dir=output_dir,
        )

    return st.session_state[paths_key]


def display_plots_ui(
    plot_paths: dict[str, list[Path]], version_id: int, real: pd.DataFrame, synth: pd.DataFrame,
) -> None:
    """Display previously generated distribution, correlation, and SHAP plots.

    Args:
        plot_paths (dict[str, list[Path]]): Plot images grouped by plot type.
        version_id (int): Denotes the version of the workflow attempt.
        real (pd.DataFrame): The original dataframe (training set).
        synth (pd.DataFrame): The synthetic dataframe.
    """
    cache_key = f"plots_{version_id}"

    if cache_key not in st.session_state:
        st.session_state[cache_key] = {
            plot_type: _cache_pngs(paths) for plot_type, paths in plot_paths.items()
        }

    plots = st.session_state[cache_key]

    tab_dist, tab_corr, tab_shap = st.tabs(
        ["Distribution plots", "Correlation plots", "SHAP discrimination plot",]
    )

    with tab_dist:
        st.write(
            "Compare the distribution of individual variables between the real and synthetic "
            "datasets to assess how well their statistical properties are preserved."
        )

        plot_viewer(
            images=plots["distributions"], plot_type="distribution", version_id=version_id,
        )

    with tab_corr:
        st.write(
            "Compare relationships between variables in the real and synthetic datasets to "
            "assess how well their correlation structures are preserved."
        )

        common_features = [col for col in real.columns if col in synth.columns]

        with st.form(key=f"correlation_selection_{version_id}"):
            selected_features = st.multiselect(
                label="**Select features for correlation analysis**",
                options=common_features,
                default=common_features,
            )

            update = st.form_submit_button("Update correlation plots")

            # TODO: include warning outputs in this section tab.

        if update:
            correlation_dir = OUTPUT_DIR / f"version_{version_id}" / "plots" / "correlations"

            selected_features = selected_features or common_features

            new_paths = _generate_correlation_plots(
                real=real,
                synth=synth,
                output_dir=correlation_dir,
                selected=selected_features,
            )

            # Update the cached paths and images
            plot_paths["correlations"] = new_paths
            plots["correlations"] = _cache_pngs(new_paths)

            # Reset plot navigation
            st.session_state[f"correlation_figure_idx_{version_id}"] = 0

        if plots["correlations"]:
            plot_viewer(
                images=plots["correlations"],
                plot_type="correlation",
                version_id=version_id,
                show_filename=True,
            )

    with tab_shap:
        st.write(
            "Identify which variables contribute most to a classifier's ability to distinguish "
            "real data from synthetic data."
        )

        plot_viewer(images=plots["shap"], plot_type="shap", version_id=version_id,)
