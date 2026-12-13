from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
import re

from anonymeter.evaluators import InferenceEvaluator, LinkabilityEvaluator, SinglingOutEvaluator
from langchain_core.runnables import RunnableConfig
from langgraph.graph.state import CompiledStateGraph
import pandas as pd
import streamlit as st
import plotly.graph_objects as go

from agentic_synth_data.evaluation.syndat_metrics import style_status
from agentic_synth_data.schemas.privacy import (
    AnonymeterInput, AttackMetrics, AttackColumns, AttackOutputs, FeatureInferenceResult,
)
from agentic_synth_data.ui.helpers import CapturedOutput, StreamlitOutput
from agentic_synth_data.utils import (
    SemanticTypes, calculate_delta, df_formatter_st, display_delta_caption, format_response,
    info_helper_message, invoke_agent, comma_sep,
)
from agentic_synth_data.prompts.evaluation import attack_column_selection_message


# ============================================================================
# Anonymeter metric description
# ============================================================================

ANONYMETER_METRIC_DESCRIPTION = {
    "singling_out": (
        "Measures whether an attacker can uniquely identify an individual "
        "record in the original dataset using information from the synthetic data."
    ),
    "linkability": (
        "Measures whether an attacker can link information about the same "
        "individual across different sets of attributes using the synthetic data."
    ),
    "inference": (
        "Measures whether an attacker can predict sensitive or unknown "
        "attribute values in the original dataset using known attributes and the synthetic "
        "data."
    ),
}


# ============================================================================
# Anonymeter metric calculation
# ============================================================================

def _calculate_singling_out(
    train: pd.DataFrame, test: pd.DataFrame, synth: pd.DataFrame, ui: bool = False,
) -> tuple["PrivacyRisk", str | None]:
    """Calculate singling out risk and capture output messages.

    Returns:
        tuple[PrivacyRisk, str | None]: Calculated privacy risk and any captured output messages.
    """
    output = StreamlitOutput(live=False) if ui else CapturedOutput()

    with redirect_stdout(output), redirect_stderr(output):
        evaluator = SinglingOutEvaluator(
            ori=train, syn=synth, max_attempts=1_000, control=test,
        )

        evaluator.evaluate()
        risk = evaluator.risk()

    return risk, output.buffer or None


def _calculate_inference(
    train: pd.DataFrame,
    test: pd.DataFrame,
    synth: pd.DataFrame,
    cols: AttackColumns,
    ui: bool = False,
) -> tuple["PrivacyRisk", str | None]:
    """Calculate inference risk and capture output messages.

    Returns:
        tuple[PrivacyRisk, str | None]: Calculated privacy risk and any captured output messages.
    """
    output = StreamlitOutput(live=False) if ui else CapturedOutput()

    with redirect_stdout(output), redirect_stderr(output):
        evaluator = InferenceEvaluator(
            ori=train,
            syn=synth,
            aux_cols=cols.inference_aux_cols,
            secret=cols.secret,
            n_attacks=min(500, len(train), len(test), len(synth),),
            control=test,
        )

        evaluator.evaluate()
        risk = evaluator.risk()

    return risk, output.buffer or None


def _calculate_linkability(
    train: pd.DataFrame,
    test: pd.DataFrame,
    synth: pd.DataFrame,
    cols: AttackColumns,
    ui: bool = False,
) -> tuple["PrivacyRisk", str | None]:
    """Calculate linkability risk and capture output messages.

    Returns:
        tuple[PrivacyRisk, str | None]: Calculated privacy risk and any captured output messages.
    """
    output = StreamlitOutput(live=False) if ui else CapturedOutput()

    with redirect_stdout(output), redirect_stderr(output):
        evaluator = LinkabilityEvaluator(
            ori=train,
            syn=synth,
            aux_cols=cols.linkability_aux_cols,
            n_attacks=min(500, len(train), len(test), len(synth),),
            control=test,
        )

        evaluator.evaluate()
        risk = evaluator.risk()

    return risk, output.buffer or None


def _calculate_per_feature_inference(
    train: pd.DataFrame, test: pd.DataFrame, synth: pd.DataFrame,
) -> dict[str, FeatureInferenceResult]:
    """Calculate inference risk for each feature using the remaining features as auxiliary
    information.

    Args:
        train (pd.DataFrame): Training portion of the real dataset.
        test (pd.DataFrame): Test portion of the real dataset.
        synth (pd.DataFrame): Synthetically generated dataset.

    Returns:
        dict[str, FeatureInferenceResult]: Inference risk estimates, warnings, and errors for each
        evaluated feature.
    """
    feature_results: dict[str, FeatureInferenceResult] = {}

    for secret in train.columns:
        aux_cols = [col for col in train.columns if col != secret]

        try:
            # Create an independent attack configuration
            feature_cols = AttackColumns(
                secret=secret,
                inference_aux_cols=aux_cols,
                linkability_aux_cols=[[], []],
                rationale="Per-feature inference risk evaluation.",
            )

            risk, output = _calculate_inference(
                train=train, test=test, synth=synth, cols=feature_cols,
            )

            feature_results[secret] = FeatureInferenceResult(
                metric=risk, warnings=anonymize_paths(output) if output else None,
            )

        except Exception as exc:
            feature_results[secret] = FeatureInferenceResult(
                error=anonymize_paths(f"{type(exc).__name__}: {exc}"),
            )

    return feature_results


# ============================================================================
# Anonymeter metric display
# ============================================================================

def calculate_attack_metrics(
    train: pd.DataFrame,
    test: pd.DataFrame,
    synth: pd.DataFrame,
    stypes: SemanticTypes,
    dtypes: dict[str, str],
    agent: CompiledStateGraph,
    config: RunnableConfig,
) -> AttackMetrics:
    """Calculate Anonymeter metrics with agent assistance for column selection.
    
    Args:
        train (pd.DataFrame): Training portion of the real dataset.
        test (pd.DataFrame): Test portion of the real dataset.
        synth (pd.DataFrame): Synthetically generated dataset.
        stypes (SemanticTypes): Semantic types assigned to each column.
        dtypes (dict[str, str]): Python storage dtypes for each column.
        agent (CompiledStateGraph): LangGraph agent used to select variables privacy metric
            calculation. Defaults to None.
        config (RunnableConfig): Configuration passed to the agent during invocation.

    Returns:
        AttackMetrics: Anonymeter privacy metric output (e.g., singling out, linkability, and 
            inference risk).
    """
    has_missing = train.isna().any().any() or test.isna().any().any()

    if has_missing: # Temporarily encode missing values as a unique marker.
        anonymeter_input = prepare_anonymeter_input(
            train=train, test=test, synth=synth, stypes=stypes, dtypes=dtypes,
        )

        train = anonymeter_input.train
        test = anonymeter_input.test
        synth = anonymeter_input.synth

    # Calculate singling out risk:
    print("\nEvaluating singling out risk...")

    so_risk, so_risk_output = _calculate_singling_out(train, test, synth,)

    write_attack_metric(metric_name="Singling out", metric=so_risk,)

    # Select columns for inference and linkability risk:
    print("\nAgent is selecting columns to calculate metrics...")

    # TODO: add agent column selection caching to verify only saved once
    cols = invoke_agent(
        prompt=attack_column_selection_message(stypes=stypes),
        model_cls=AttackColumns,
        agent=agent,
        config=config,
    )

    print(
        "Columns selected for the following privacy metric calculation:\n"
        "- Linkability:\n"
        f"  - First auxiliary set: {comma_sep(cols.linkability_aux_cols[0])}\n"
        f"  - Second auxiliary set: {comma_sep(cols.linkability_aux_cols[1])}\n"
        "- Inference:\n"
        f"  - Auxiliary columns: {comma_sep(cols.inference_aux_cols)}\n"
        f"  - Secret column: {cols.secret}\n\n"
        f"Rationale:"
    )

    format_response(cols.rationale)

    # Calculate inference risk:
    print("\nEvaluating inference risk...")

    inference_risk, inference_risk_output = _calculate_inference(
        train=train, test=test, synth=synth, cols=cols,
    )

    write_attack_metric(metric_name="Inference", metric=inference_risk,)

    print("\nEvaluating per-feature inference risk...")

    feature_results = _calculate_per_feature_inference(
        train=train, test=test, synth=synth,
    )

    display_per_feature_inference(feature_results=feature_results)

    # Calculate linkability risk:
    print("\nEvaluating linkability risk...")

    linkability_risk, link_risk_output = _calculate_linkability(
        train=train, test=test, synth=synth, cols=cols,
    )

    write_attack_metric(metric_name="Linkability", metric=linkability_risk,)

    outputs = AttackOutputs(
        singling_out=anonymize_paths(so_risk_output),
        inference=anonymize_paths(inference_risk_output),
        linkability=anonymize_paths(link_risk_output),
    )

    return AttackMetrics(
        singling_out=so_risk,
        inference=inference_risk,
        linkability=linkability_risk,
        cols=cols,
        output_messages=outputs,
    )


def calculate_attack_metrics_ui(
    train: pd.DataFrame,
    test: pd.DataFrame,
    synth: pd.DataFrame,
    stypes: SemanticTypes,
    dtypes: dict[str, str],
    key_prefix: str,
    prev_metrics: AttackMetrics | None = None,
    agent: CompiledStateGraph | None = None,
    config: RunnableConfig  | None = None,
) -> AttackMetrics:
    """Calculate Anonymeter metrics with agent assistance for column selection (UI).

    Args:
        train (pd.DataFrame): Training portion of the real dataset.
        test (pd.DataFrame): Test portion of the real dataset.
        synth (pd.DataFrame): Synthetically generated dataset.
        stypes (SemanticTypes): Semantic types assigned to each column.
        dtypes (dict[str, str]): Python storage dtypes for each column.
        agent (CompiledStateGraph | None): LangGraph agent used to select variables privacy metric
            calculation. Defaults to None.
        config (RunnableConfig | None = None): Configuration passed to the agent during invocation.
            Defaults to None.

    Returns:
        AttackMetrics: Anonymeter privacy metric output (e.g., singling out, linkability, and 
        inference risk).
    """
    st.subheader("Privacy metrics")
    st.write(
        "The synthetic dataset should also preserve privacy such that no sensitive information can "
        "be derived nor determined from the dataset. We record the following metrics from "
        "Anonymeter to determine the dataset's privacy."
    )

    anonymeter_input = prepare_anonymeter_input(
        train=train, test=test, synth=synth, stypes=stypes, dtypes=dtypes,
    )

    train = anonymeter_input.train
    test = anonymeter_input.test
    synth = anonymeter_input.synth

    # Calculate singling out risk:
    with st.spinner("Evaluating singling out risk..."):
        so_risk, so_risk_output = _calculate_singling_out(train, test, synth, True,)

    write_attack_metric_ui(
        metric_name="Singling out",
        metric=so_risk,
        description=ANONYMETER_METRIC_DESCRIPTION["singling_out"],
        key_prefix=key_prefix,
        previous_value=prev_metrics.singling_out.value if prev_metrics is not None else None,
    )

    # TODO: Replace user path name as usr for the output messages (agent will see file path but not user id).
    if so_risk_output:
        show_anonymeter_warning_ui(so_risk_output)

    st.divider()

    # Select columns for inference and linkability risk:
    plan_key = "attack_col_selection_plan"

    if plan_key not in st.session_state:
        with st.spinner("Agent is selecting columns to calculate metrics..."):
            st.session_state[plan_key] = invoke_agent(
                prompt=attack_column_selection_message(stypes=stypes),
                model_cls=AttackColumns,
                agent=agent,
                config=config,
                ui=True,
            )

    attack_col_plan = st.session_state[plan_key]

    info_helper_message(
        message="Agent has selected columns for inference and linkability risk assessment.",
        context="The agent was reminded of the variable names and their semantic types.",
        key=f"{key_prefix}_privacy_metric_column_selection",
    )

    expand_col_selection_ui(cols=attack_col_plan)

    st.divider()

    # Calculate inference risk:
    with st.spinner("Evaluating inference risk..."):
        inference_risk, inference_risk_output = _calculate_inference(
            train=train, test=test, synth=synth, cols=attack_col_plan, ui=True,
        )

    write_attack_metric_ui(
        metric_name="Inference",
        metric=inference_risk,
        description=ANONYMETER_METRIC_DESCRIPTION["inference"],
        key_prefix=key_prefix,
        previous_value=prev_metrics.inference.value if prev_metrics is not None else None,
    )

    if inference_risk_output:
        show_anonymeter_warning_ui(inference_risk_output)

    with st.spinner("Evaluating per-feature inference risk..."):
        feature_results = _calculate_per_feature_inference(
            train=train, test=test, synth=synth,
        )

    display_per_feature_inference_ui(feature_results=feature_results)

    st.divider()

    # Calculate linkability risk:
    with st.spinner("Evaluating linkability risk..."):
        linkability_risk, link_risk_output = _calculate_linkability(
            train=train, test=test, synth=synth, cols=attack_col_plan, ui=True,
        )

    write_attack_metric_ui(
        metric_name="Linkability",
        metric=linkability_risk,
        description=ANONYMETER_METRIC_DESCRIPTION["linkability"],
        key_prefix=key_prefix,
        previous_value=prev_metrics.linkability.value if prev_metrics is not None else None,
    )

    if link_risk_output:
        show_anonymeter_warning_ui(link_risk_output)

    outputs = AttackOutputs(
        singling_out=anonymize_paths(so_risk_output),
        inference=anonymize_paths(inference_risk_output),
        linkability=anonymize_paths(link_risk_output),
    )

    return AttackMetrics(
        singling_out=so_risk,
        inference=inference_risk,
        linkability=linkability_risk,
        cols=attack_col_plan,
        output_messages=outputs,
        feature_inference=feature_results,
    )


def display_attack_metrics_ui(
    attack_metrics: AttackMetrics,
    description: dict[str, str],
    key_prefix: str,
    prev_metrics: AttackMetrics | None = None,
) -> None:
    """Display what was calculated from Anonymeter's functions and the variables that were used
    to calculate the metrics. This is done because, unlike Syndat, these functions take longer to 
    run.

    Args:
        attack_metrics (AttackMetrics): Stores information regarding privacy metrics to be 
            displayed.
        description (dict[str, str]): Quick overview of attack metrics.
        previous_value (AttackMetrics | None): Anonymeter privacy metric output (e.g., singling out,
            linkability, and inference risk).
    """
    st.subheader("Privacy metrics")
    st.write(
        "The synthetic dataset should also preserve privacy such that no sensitive information can "
        "be derived nor determined from the dataset. We record the following metrics from "
        "Anonymeter to determine the dataset's privacy."
    )

    singling_out_risk = attack_metrics.singling_out
    inference_risk = attack_metrics.inference
    linkability_risk = attack_metrics.linkability
    cols = attack_metrics.cols

    outputs = attack_metrics.output_messages

    write_attack_metric_ui(
        metric_name="Singling out",
        metric=singling_out_risk,
        description=description["singling_out"],
        key_prefix=key_prefix,
        previous_value=prev_metrics.singling_out.value if prev_metrics is not None else None,
    )

    if outputs.singling_out:
        show_anonymeter_warning_ui(outputs.singling_out)

    info_helper_message(
        message="Agent has selected columns for inference and linkability risk assessment.",
        context="The agent was reminded of the variable names and their semantic types.",
        key=f"{key_prefix}_privacy_metric_column_selection_displayed",
    )

    expand_col_selection_ui(cols=cols)

    write_attack_metric_ui(
        metric_name="Inference",
        metric=inference_risk,
        description=description["inference"],
        key_prefix=key_prefix,
        previous_value=prev_metrics.inference.value if prev_metrics is not None else None,
    )

    if outputs.inference:
        show_anonymeter_warning_ui(outputs.inference)

    display_per_feature_inference_ui(attack_metrics.feature_inference)

    write_attack_metric_ui(
        metric_name="Linkability",
        metric=linkability_risk,
        description=description["linkability"],
        key_prefix=key_prefix,
        previous_value=prev_metrics.linkability.value if prev_metrics is not None else None,
    )

    if outputs.linkability:
        show_anonymeter_warning_ui(outputs.linkability)


def display_per_feature_inference(
    feature_results: dict[str, FeatureInferenceResult],
) -> None:
    """Display individual and aggregate feature inference risk results (CLI).

    Args:
        feature_results (dict[str, FeatureInferenceResult]): Inference risk
            estimates, warnings, and errors for each evaluated feature.
    """
    if not feature_results:
        return

    inference_table, average, summary = _prepare_feature_inference_results(
        feature_results=feature_results,
    )

    print("\nInference risk per feature:")

    print(
        inference_table.to_string(
            index=False,
            formatters={"Inference risk": "{:.2%}".format},
            na_rep="—",
        )
    )

    print(
        f"\nAverage inference risk: {f'{average:.2%}' if average is not None else 'N/A'}"
    )

    print(summary)


def display_per_feature_inference_ui(feature_results: dict[str, FeatureInferenceResult]) -> None:
    """Display individual and aggregate feature inference risk results.

    Args:
        feature_results (dict[str, FeatureInferenceResult]): Inference risk estimates, warnings,
            and errors for each evaluated feature.
    """
    if not feature_results:
        return

    inference_table, average, summary = _prepare_feature_inference_results(
        feature_results=feature_results,
    )

    with st.expander("**Click to view inference risk per feature**"):
        st.write(
            "#### Inference Risk:\n"
            "Measures the extent to which information about an individual can be "
            "inferred using synthetic data. Values closer to 0 indicate lower "
            "estimated privacy risk."
        )

        styled_inference_table = (
            inference_table.style.map(style_status, subset=["Status"])
            .format({"Inference risk": "{:.2%}"}, na_rep="—")
        )

        df_formatter_st(styled_inference_table)

        st.metric(
            label="**Average Inference Risk**",
            value=f"{average:.2%}" if average is not None else "N/A",
        )

        st.caption(summary)


def _prepare_feature_inference_results(
    feature_results: dict[str, FeatureInferenceResult],
) -> tuple[pd.DataFrame, float | None, str]:
    """Prepare per-feature inference risk results for display.

    Args:
        feature_results (dict[str, FeatureInferenceResult]): Inference risk estimates,
            warnings, and errors for each evaluated feature.

    Returns:
        tuple[pd.DataFrame, float | None, str]: Inference risk table, average risk
            across reliable evaluations, and summary message.
    """
    inference_rows = []

    for feature, result in feature_results.items():
        metric = result.metric
        output = result.warnings or ""
        error = result.error

        # Anonymeter baseline sanity-check failure
        unreliable = (
            "as good or worse as baseline" in output.lower()
            or "cannot be trusted" in output.lower()
        )

        risk_value = metric.value if metric is not None else None

        if error or risk_value is None or pd.isna(risk_value):
            status = "Failed"

        elif unreliable:
            status = "Unreliable"

        elif risk_value < 0.10:
            status = "Negligible"

        elif risk_value < 0.20:
            status = "Moderate"

        else:
            status = "High"

        inference_rows.append({
            "Column": feature,
            "Inference risk": risk_value,
            "Status": status,
            "Warnings": "Yes" if output.strip() else "No",
        })

    inference_table = pd.DataFrame(
        inference_rows,
        columns=["Column", "Inference risk", "Status", "Warnings"],
    )

    # Average across reliable feature evaluations
    valid_risks = inference_table.loc[
        inference_table["Status"].isin(["Negligible", "Moderate", "High"]),
        "Inference risk",
    ]

    average_inference_risk = (
        float(valid_risks.mean()) if not valid_risks.empty else None
    )

    summary = (
        f"Average across {len(valid_risks)} of {len(inference_table)} evaluated "
        "features. Failed or unreliable evaluations are excluded."
    )

    return inference_table, average_inference_risk, summary


# ============================================================================
# UI and CLI helpers
# ============================================================================

def write_attack_metric(metric_name: str, metric: "PrivacyRisk",) -> None:
    """Display privacy metric information.

    Args:
        metric_name (str): Name of the metric (for display).
        metric (PrivacyRisk): Details (e.g., value and confidence interval) for each metric.
    """
    print(
        f"\n🠊 {metric_name} risk:\n "
        f"- Value: {round(metric.value*100, 3)}%\n  "
        f"- Confidence interval: between {round(metric.ci[0]*100,3)}% and "
        f"{round(metric.ci[1]*100,3)}%"
    )


def anonymize_paths(message: str | None) -> str | None:
    """Anonymize the current user's home directory in output messages.

    Args:
        message (str): Anonymeter warning output.

    Returns:
        str | None: 
        - str: Anonymized path.
        - None: Input message was None, return None.
    """
    if message is None:
        return None

    home = Path.home()
    replacement = home.parent / "usr"
    return message.replace(str(home), str(replacement))


def round_output_floats(text: str, decimals: int = 3) -> str:
    """Round floating point numbers in a captured output.

    Args:
        text (str): Text from captured output
        decimals (int, optional): Number of decimals. Defaults to 3.

    Returns:
        str: The captured output with rounded floats.
    """
    return re.sub(
        r"-?\d+\.\d+(?:[eE][+-]?\d+)?",
        lambda match: f"{float(match.group()):.{decimals}f}",
        text,
    )


def show_anonymeter_warning_ui(output: str) -> None:
    """Show Anonymeter UserWarning initially and add an expandable box to allow for more information
    to be visible (UI).

    Args:
        output (str): Function output warning message.
    """
    start = output.find("UserWarning:")

    if start != -1:
        warning_summary = output[start:].replace(
            "UserWarning", ":orange-background[:orange[:material/error: **UserWarning**]]"
        )

        with st.expander(round_output_floats(warning_summary)):
            st.warning(output)


def display_privacy_risk_ui(
    label: str,
    value: "PrivacyRisk",
    ci_lower: float,
    ci_upper: float,
    key_prefix: str,
    previous_value: float | None = None,
) -> None:
    """Display a privacy risk estimate and its confidence interval (UI).

    Args:
        label (str): Type of privacy risk metric.
        value (PrivacyRisk): Resulting value.
        ci_lower (float): Lower confidence interval.
        ci_upper (float): Upper confidence interval.
        previous_value (PrivacyRisk | None): Privacy risk estimate from
            the previous version. Defaults to None (initial version).
    """
    st.metric(
        label=f"**{label}**",
        value=f"{value:.2%}",
        delta=calculate_delta(
            current=value,
            previous=previous_value,
            decimals=2,
            percentage=True,
        ),
        delta_color="inverse",
    )

    display_delta_caption(previous_value=previous_value)

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=[value * 100],
            y=[0],
            mode="markers",
            marker={"size": 12},
            error_x={
                "type": "data",
                "symmetric": False,
                "visible": True,
                "array": [(ci_upper - value) * 100],
                "arrayminus": [(value - ci_lower) * 100],
                "thickness": 3,
                "width": 8,
            },
            hovertemplate="Risk: %{x:.1f}%<extra></extra>",
        )
    )

    fig.update_layout(
        height=160,
        margin={"l": 10, "r": 20, "t": 10, "b": 35,},
        showlegend=False,
        xaxis={"title": "Privacy risk (%)", "range": [0, 100]},
        yaxis={"visible": False, "range":[-1, 1],},
    )

    st.plotly_chart(fig, width="stretch", key=f"{key_prefix}_privacy_risk_{label}",)

    st.caption(f"95% confidence interval: {ci_lower:.1%} – {ci_upper:.1%}")


def write_attack_metric_ui(
    metric_name: str,
    metric: "PrivacyRisk",
    description: str,
    key_prefix: str,
    previous_value: float | None = None,
) -> None:
    """Display privacy metric information.

    Args:
        metric_name (str): Name of the metric (for display).
        metric (PrivacyRisk): Details (e.g., value and confidence interval) for each metric.
        description (str): Basic explanation of the metric for a quick overview.
        previous_value (PrivacyRisk | None): Privacy risk estimate from the previous version.
            Defaults to None (initial version).
    """
    st.write(
        f"#### {metric_name} risk:\n"
        f"{description}\n"
    )

    display_privacy_risk_ui(
        label=f"{metric_name} risk",
        value=metric.value,
        ci_lower=metric.ci[0],
        ci_upper=metric.ci[1],
        key_prefix=key_prefix,
        previous_value=previous_value,
    )


def expand_col_selection_ui(cols: AttackColumns) -> None:
    """Display an expandable view of which columns were selected by the agent and why.

    Args:
        cols (AttackColumns): Agent suggested attack columns for inference and linkability
            calculation.
    """
    with st.expander("Click to view details on column selection."):
        st.write(
            "Columns selected for the following privacy metric calculation:\n"
            "- **Linkability:**\n"
            f"  - **First auxiliary set:** {comma_sep(cols.linkability_aux_cols[0])}\n"
            f"  - **Second auxiliary set:** {comma_sep(cols.linkability_aux_cols[1])}\n"
            "- **Inference:**\n"
            f"  - **Auxiliary columns:** {comma_sep(cols.inference_aux_cols)}\n"
            f"  - **Secret column:** {cols.secret}\n\n"
            f"**Rationale:** {cols.rationale}"
        )


# ============================================================================
# Anonymeter data preparation
# ============================================================================

def value_exists(candidate: object, *dfs: pd.DataFrame) -> bool:
    """Return whether a value occurs anywhere in any supplied dataframe."""
    return any(df.eq(candidate).any().any() for df in dfs)


def find_unique_string(*dfs: pd.DataFrame) -> str:
    """" Find a unique string that can be used a fill in for missing values
    such that Anonymeter may be applied.

    Returns:
        str: Missing value marker applied.
    """
    base = "__missing__"
    candidate = base
    counter = 1

    while value_exists(candidate, *dfs):
        candidate = f"{base}_{counter}"
        counter += 1

    return candidate


def find_unique_integer(*dfs: pd.DataFrame) -> int:
    """" Find a unique integer that can be used a fill in for missing values
    such that anonymeter may be applied.
    
    Returns:
        str: Missing value marker applied.
    """
    candidate = -999

    while value_exists(candidate, *dfs):
        candidate -= 1

    return candidate


def find_unique_float(*dfs: pd.DataFrame) -> float:
    """" Find a unique float that can be used a fill in for missing values
    such that anonymeter may be applied.
    
    Returns:
        str: Missing value marker applied.
    """
    candidate = -999.5

    while value_exists(candidate, *dfs):
        candidate -= 1

    return candidate


def select_missing_marker(
    semantic_type: str,
    dtype: str,
    *dfs: pd.DataFrame,
) -> str | int | float:
    """Select a unique missing value marker that is compatible with
    the column's semantic type and Python storage dtype.

    Args:
        semantic_type (str): Integer, float, categorical, etc.
        dtype (str): Python storage dtype (default is majority).

    Returns:
        str | int | float: A unique value that is not present in the
        dataframes provided.
    """
    if semantic_type == "Integer":
        return find_unique_integer(*dfs)

    if semantic_type == "Float":
        return find_unique_float(*dfs)

    if semantic_type in {"Categorical", "Ordinal"}:
        if dtype == "Int64":
            return find_unique_integer(*dfs)
        if dtype == "string":
            return find_unique_string(*dfs)

    if semantic_type == "Boolean":
        return find_unique_string(*dfs)


def prepare_anonymeter_input(
    train: pd.DataFrame,
    test: pd.DataFrame,
    synth: pd.DataFrame,
    stypes: SemanticTypes,
    dtypes: dict[str, str],
) -> AnonymeterInput:
    """Prepare copies of train, test, and synthetic dataframes for Anonymeter evaluation
    in the event that there are missing values. Missing values are temporarily replaced
    with unique markers that are compatible with each column's data type.

    Args:
        train (pd.DataFrame): Training portion of the real dataset.
        test (pd.DataFrame): Test portion of the real dataset.
        synth (pd.DataFrame): Synthetically generated dataset.
        stypes (SemanticTypes): Semantic types assigned to each column.
        dtypes (dict[str, str]): Python storage dtypes for each column.

    Returns:
        AnonymeterInput: Prepared dataframe copies and the missing value markers applied to
        each column.
    """
    train = train.copy()
    test = test.copy()
    synth = synth.copy()

    frames = (train, test, synth)
    markers:dict[str, str | int | float] = {}

    for col, semantic_type in stypes.items():
        if any(df[col].isna().any() for df in frames):
            marker = select_missing_marker(semantic_type, dtypes[col], *frames,)
            markers[col] = marker

            for df in frames:
                df[col] = df[col].fillna(marker)

    for col, dtype in dtypes.items():
        for df in frames:
            if stypes[col] == "Boolean":
                df[col] = df[col].astype(str)

            elif dtype in {"Int64", "int64"}:
                df[col] = pd.to_numeric(df[col]).astype("int64")

            elif dtype == "float64":
                df[col] = df[col].astype("float64")

            elif dtype in {"string", "object"}:
                df[col] = df[col].astype(str)

    return AnonymeterInput(train=train, test=test, synth=synth, missing_markers=markers,)
