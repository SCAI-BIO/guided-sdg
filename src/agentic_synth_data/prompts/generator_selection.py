from textwrap import dedent
from typing import Any, get_args

from agentic_synth_data.config import SynthesisRequest
from agentic_synth_data.utils import GeneratorName, SemanticTypes, comma_sep


# NOTE: missingness per column could also be input here
def generator_selection_message(
    request: SynthesisRequest, stypes: SemanticTypes, profile: dict[str, Any],
) -> str:
    """Create prompt for synthetic data generator selection."""
    generator_list = comma_sep(list(get_args(GeneratorName.__value__))) # pylint: disable=no-member
    return dedent(f"""
    Current workflow step: Select an appropriate synthetic data generator based on the training 
    dataset characteristics and user preferences.

    Shape: {profile["shape"]}

    Current synthesis request (including desired synthetic row count):
    {request.model_dump()}

    Semantic types:
    {stypes}

    Number of unique values per column:
    {profile['col_nunique']}

    Summary statistics for numerical columns:
    {profile['num_summary']}

    Correlation method: {profile['corr_method']}

    Correlations between numerical columns:
    {profile['num_corr']}

    ============================================================
    Generator selection
    ============================================================

    Allowed generators:
    {generator_list}

    Selection rules:
    - If request["generator"]["name"] is not "auto", retain the requested generator and explain 
    any concerns in "warning".
    - If request["generator"]["name"] is "auto", select an appropriate generator based on 
    dataset characteristics and user preferences.
    - Prioritize differentially private generators when privacy is explicitly prioritized, but do 
    not exclude non-differentially private alternatives unless differential privacy is a strict 
    requirement.
    - Differential privacy provides a formal privacy guarantee under specified conditions, but 
    non-differentially private generators may also produce data with low empirical privacy risk.

    General selection guidelines:
    - Differentially private, mostly categorical data: PrivBayes.
    - Differentially private, mostly numerical or mixed data: PATEGAN.
    - Standard, mostly categorical data: BayesianNet.
    - Standard, mostly numerical or mixed data: CTGAN.
    - These mappings are general guidelines, not strict rules. Justify deviations based on dataset 
    characteristics and privacy requirements.

    Dataset considerations:
    - Generator suitability depends on dataset size, feature types, cardinality, feature dependencies, 
    missingness, and generator limitations.
    - Small training datasets may limit the ability of complex generators to learn realistic distributions.
    - Datasets with many categorical columns may favor generators designed for discrete relationships.
    - Strong feature dependencies may favor generators capable of modeling multivariate 
    relationships.
    - High-cardinality categorical features may introduce additional modeling challenges.
    - Assess suitability based on the available training data, not the requested synthetic sample size.
    - Consider that subsequent missing value handling may reduce the number of available training samples.
    - Consider the potential trade-off between differential privacy and statistical fidelity.

    ============================================================
    Response requirements
    ============================================================

    Warning rules:
    - If the selected generator appears unsuitable or conflicts with user requirements, explain the 
    concern in "warning".
    - Identify a potentially more appropriate alternative in "rationale" without overriding an 
    explicitly selected generator.
    - Otherwise, return an empty warning list.

    Rationale and description rules:
    - Justify the selection using specific training dataset characteristics rather than relying solely 
    on privacy mode or generator family assumptions.
    - Focus on expected statistical fidelity and privacy requirements.
    - Explain the suitability of the selected generator relative to the most relevant alternative.
    - Provide dataset-specific advantages and disadvantages rather than generic generator characteristics.
    - Do not guarantee fidelity or privacy outcomes before evaluation.
    - Avoid repetition, unsupported assumptions, and references to selection rules.
    - Be concise.

    Return exactly ONE valid JSON object.
    No markdown. No prose outside the JSON.
    Do not include ```json.
    Do not include trailing commas or null values.

    JSON format:
    {{
      "generator": "generator_name",
      "pros": "Briefly describe the BENEFITS given the dataset's information.",
      "cons": "Briefly describe the DRAWBACKS given the dataset's information.",
      "rationale": "Briefly justify the choice in the context of the dataset.",
      "warning": []
    }}
    """)


def generator_review_message(selected_mechanism):
    """Create prompt for reviewing a selected synthetic data generator."""
    return dedent(f"""
    The following generator is being considered:
    {selected_mechanism}

    Instructions:
    - Reassess the proposed generator based on available dataset characteristics and user 
    preferences.
    - Give pros, cons, rationale, and relevant warnings.
    - Consider statistical fidelity, privacy requirements, and missing value compatibility.
    - Explain relevant trade-offs compared to the previously selected or recommended generator.
    - Critically assess the user's choice without automatically accepting or rejecting it.
    - Retain the proposed generator unless there is a substantial reason to recommend against it.
    - Do not assume unavailable dataset characteristics or guarantee generation outcomes.
    """)
