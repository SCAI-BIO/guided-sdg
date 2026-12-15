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

    Shape: {profile["shape"]}.

    Current synthesis request (including desired synthetic row count):
    {request.model_dump()}

    Semantic types:
    {stypes}

    Number of unique values per column: 
    {profile['col_nunique']}

    Summary statistics for numerical columns:
    {profile['num_summary']}

    Correlation method: {profile['corr_method']}

    Correlation between numeric columns:
    {profile['num_corr']}

    ============================================================
    Generator selection
    ============================================================

    Allowed generators:
    {generator_list}

    Selection rules:
    - If request["generator"]["name"] is not "auto", retain the requested generator and explain 
    any concerns in "warning".
    - If request["generator"]["name"] is "auto", select an appropriate generator based on the 
    dataset characteristics and user preferences.
    - Consider the user's privacy preferences when selecting a generator.
    - Prioritize differentially private generators when privacy is explicitly prioritized, but do 
    not exclude non-differentially private alternatives unless differential privacy is a strict 
    requirement.
    - Non-differentially private generators may also produce synthetic data with low empirical 
    privacy risk.
    - Differential privacy provides a formal privacy guarantee under its specified conditions but 
    does not necessarily imply lower empirical privacy risk than every non-differentially private 
    alternative.
    - Assess expected generator suitability based on both privacy considerations and dataset 
    characteristics.

    General selection guidelines:
    - Differentially private, mostly categorical data: PrivBayes.
    - Differentially private, mostly numerical or mixed data: PATEGAN.
    - Standard, mostly categorical data: BayesianNet.
    - Standard, mostly numerical or mixed data: CTGAN.
    - These mappings are general guidelines, not strict rules. Justify deviations based on dataset 
    characteristics and privacy requirements.

    Generator selection principles:
    - There is no universally best generator.
    - Generator suitability depends on dataset size, feature types, cardinality, generator 
    limitations and feature dependencies.
    - Do not assume that differential privacy implies better utility or fidelity.
    - Do not assume that non-private generators are always preferable.
    - Differential privacy is one consideration among many and may reduce utility in some datasets.
    - Select the generator that is expected to provide the best balance between privacy 
    requirements, fidelity, and utility for this dataset.
    - Use the dataset characteristics provided above rather than relying solely on generator family 
    assumptions.

    Dataset considerations:
    - Small datasets may limit the ability of complex generators to learn realistic distributions.
    - Datasets with many categorical columns may favor generators designed for discrete relationships.
    - Strong feature dependencies may favor generators capable of preserving multivariate 
    relationships.
    - High-cardinality categorical features may introduce additional modeling challenges.
    - Differential privacy may introduce a trade-off between privacy protection and statistical 
    fidelity.
    - Do not assume a particular generator will achieve better fidelity without empirical evaluation.

    ============================================================
    Response requirements
    ============================================================

    Warning rules:
    - If the selected generator appears unsuitable or conflicts with user requirements, explain the 
    concern in "warning".
    - Identify a potentially more appropriate alternative in "rationale" without overriding an 
    explicitly selected generator.
    - Otherwise, return an empty warning list.

    Rationale requirements:
    - Reference specific dataset characteristics.
    - Explain why the selected generator is appropriate relative to the most relevant alternative.
    - Do not justify a choice solely based on privacy mode.
    - Justify the expected suitability of the generator based on the available dataset 
    characteristics.
    - Focus on expected statistical fidelity, privacy requirements, and dataset characteristics.
    - Do not guarantee fidelity or privacy outcomes before evaluation.

    Description rules:
    - Provide dataset-specific advantages and disadvantages rather than generic generator 
    characteristics.
    - Avoid repetition and unsupported assumptions.
    - Do not refer to the selection rules.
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
