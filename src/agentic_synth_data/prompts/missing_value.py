from textwrap import dedent
from typing import Any
from collections.abc import Hashable

from agentic_synth_data.utils import SemanticTypes


def missing_value_prompt(
    proportion_missing_train: dict[Hashable, Any],
    rows_with_missing_train: int,
    total_rows_train: int,
    request: dict[str, Any],
    stypes: SemanticTypes,
) -> str:
    """Create prompt for missing value handling recommendations."""
    return dedent(f"""
    Current workflow step: Recommend an appropriate missing value handling strategy given the 
    training set's characteristics.

    Missing value proportions per column: {proportion_missing_train}

    Rows with at least one missing value: {rows_with_missing_train}

    Total rows for: {total_rows_train}

    Current synthesis request:
    {request}
    - The synthesis request states the desired number of samples to be generated if fixed is 
    selected (i.e., request['sample_size']['fixed']['value']).

    Semantic types:
    {stypes}

    Allowed modes:
    - remove
    - impute

    Allowed imputation methods:
    - SimpleImputer

    Allowed categorical strategies:
    - most_frequent
    - constant

    Allowed numerical strategies:
    - mean
    - median
    - most_frequent 

    Rules:
    - If a setting is "auto", recommend an appropriate option based on the available information.
    - Consider missing value proportions, affected row counts, dataset size, semantic types, and 
    user preferences.
    - Prefer removal when few rows are affected and sufficient training data would remain.
    - Prefer imputation when removal would result in substantial data loss.
    - Consider the potential distortion of feature distributions and relationships introduced by 
    removal or imputation.
    - Do not assume feature distributions or missingness mechanisms without supporting information.
    - If a user-selected option is inappropriate, identify the concern in "warning" and explain a 
    more suitable alternative in "rationale".

     Output rules:
    - Only use the allowed modes, methods, and strategies.
    - If mode is "impute", imputation_method and both categorical and numerical strategies must be 
    specified.
    - If mode is "remove", imputation_method and both strategies must be null.

    Return exactly one valid JSON object.
    Do not write prose outside the JSON.
    You must use this exact flat schema.
    Do not include ```json.  

    JSON format:
    {{
        "mode": "impute",
        "imputation_method": "SimpleImputer",
        "categorical_strategy": "most_frequent",
        "numerical_strategy": "mean",
        "warning": [],
        "rationale": "Brief explanation framed by the dataset's information."
    }}
    """)


def missing_feedback_prompt(prompt: str, feedback: str) -> str:
    """Create prompt for revising a missing value handling recommendation."""
    return dedent(f"""
    {prompt}

    The user rejected the previous plan and gave this feedback:
    {feedback}

    Instructions:
    - Revise the missing value handling plan based on the user's feedback.
    - Assess whether the requested changes are appropriate for the dataset.
    - If the requested changes are inappropriate or unsupported, explain the concerns in "warning" 
    and recommend a suitable alternative.
    - If the user asks a question, address it in "rationale".
    - Justify any changes to the previous recommendation.
    - Retain the original constraints and JSON schema.

    Return exactly one valid JSON object.
    No markdown. No prose outside the JSON.
    """)
