from textwrap import dedent

from agentic_synth_data.report import Report
from agentic_synth_data.schemas.agent_evaluation import AgentEval
from agentic_synth_data.schemas.synthesis_request import SynthesisRequest
from agentic_synth_data.utils import GENERATORS_SUPPORTING_MISSING_VALUES, GeneratorName


def revision_prompt(
    request: SynthesisRequest, report: Report, agent_decision: AgentEval,
) -> str:
    """Remind agent of all steps taken so far the latest attempt in the workflow and other outputs
    associated with that attempt. This then prompts the agent to recommend a generator update
    (no params at this point).
    """
    if len(report.prep.missing_markers_detected) > 0:
        missing_markers = dedent(f"""
            Missing value markers:
            - Detected (character and count): {report.prep.missing_markers_detected}
            - Replaced as null (character): {report.prep.missing_markers_replaced}
        """)

    else:
        missing_markers = "No missing value markers were detected."

    if request.missing_values.mode is not None:
        missing_handling = dedent(f"""
            Missing value handling:
            Number of missing values before:
            - Train set: {report.prep.train_missing_before}
            - Test set: {report.prep.test_missing}

            Number of missing values after:
            - Train set: {report.prep.train_missing_after}

            Type of missing value handling applied:
            {request.missing_values.model_dump()}
        """)

    else:
        if report.prep.train_missing_before == 0:
            missing_handling = (
                "- Missing value handling was not applied, no missing values present."
            )

        if request.generator.name in GENERATORS_SUPPORTING_MISSING_VALUES:
            missing_handling = (
                "- Missing value handling was not applied, the generator used "
                "allows for missing values."
            )

        else:
            missing_handling = "Missing value  handling was not applied."

    return dedent(f"""
    The workflow should be revised. For now, only start with generator selection.
    Input dataframe shape: {report.input.original_shape}
    Prepared training set shape (used as an input for generating synthetic data): {
        report.input.prep_train_shape
    }
    - Note: shape will only be lower than input if missing values are not handled.
    Synthetic dataframe shape: {report.gen.synth_shape}

    {missing_markers}

    The detected dataframe dtypes: {report.prep.dtypes}

    The detected dataframe semantic types: {report.prep.stypes}

    Correlations (numerical values only):
    {report.prep.profile}

    Chosen generator: {request.generator.name}

    {missing_handling}

    Syndat metrics:
    Average jsd: {round(report.evaluate.syndat.jsd['jsd_AVERAGE'], 4)}
    Normalized correlation difference: {round(report.evaluate.syndat.norm_corr_diff, 4)}
    Discriminator AUC: {
        round(report.evaluate.syndat.discrim_auc, 4)
        if report.evaluate.syndat.discrim_auc is not None
        else "Not calculated"
    }

    Your recent evaluation after generation:
    - Status: {agent_decision.status}
    - Recommendation: {agent_decision.recommendation}
    - Rationale: {agent_decision.rationale}

    Allowed revision scope:
    - You may only suggest changes to generator selection.
    - Do not suggest missing value handling changes.
    - Do not suggest dtype changes.
    - Do not suggest semantic type changes.
    - Do not suggest sample size changes.
    - Do not suggest privacy mode changes.
    - Do not suggest generator parameter changes.

    Available generators:
    - CTGAN_r4r
    - CTGAN_sdr
    - CTGAN_sdv
    - PATEGAN
    - BayesianNet
    - PrivBayes
    - STaSy_r4r
    - STaSy_original
    - TVAE
    - GaussianCopula

    Return valid JSON only with this structure:
    {{
    "options": [
        {{
        "id": "option_1",
        "generator_name": "CTGAN",
        "reason": "short reason based on evaluation metrics"
        }}
    ]
    }}

    Give 1 to 3 options.
    Provide at least one valid revision option. The options list must not be empty.
    """)


def parameter_revision_prompt(selected_mechanism: GeneratorName) -> str:
    return dedent(f"""
    The following generator has been selected {selected_mechanism}.

    Infer whether its default parameters should be updated:

    Default parameters:
    - PATEGAN: eps=1, delta=1e-5, infer_ranges=False, num_teachers=10, n_iters=100, batch_size=128, learning_rate=1e-4, multiprocess=False
    - BayesianNet: histogram_bins=10, degree=1, infer_ranges=False, multiprocess=True, seed=None
    - PrivBayes: histogram_bins=10, degree=1, epsilon=.1, infer_ranges=False, multiprocess=True, seed=None
    - CTGAN: embedding_dim=128, gen_dim=(256, 256), dis_dim=(256, 256), l2scale=1e-6, batch_size=500, epochs=300, multiprocess=False

    Parameters that can be changed for each model:
    PATEGAN:
    - eps: float between 0.0 and 7.0
    PrivBayes:
    - epsilon: float between 0.0 and 1.0
    CTGAN: No parameter updates allowed.
    BayesianNet: No parameter updates allowed.

    Return valid JSON only with this structure:
    {{"epochs": 500}}
    """)


def missing_revision_prompt(request: SynthesisRequest) -> str:
    return dedent(f"""
    The workflow should be revised. A generator was selected that does not allow for missing values.

    The previous missing value handling strategy was:
    {request.missing_values.model_dump()}

    Pay attention to the number of missing values present as well as your previous assessments and 
    potential conversations to inform your suggestion. Decide whether any changes are recommended.

    Allowed modes:
    - remove
    - impute

    Allowed imputation_method values:
    - SimpleImputer

    Allowed categorical_strategy values:
    - most_frequent
    - constant

    Allowed numerical_strategy values:
    - mean
    - median
    - most_frequent

    Rules:
    - If the mode value has a key of the same name (impute), all entries within that key must be filled.
    - If there are no missing values, recommend mode "remove" and explain that no rows will be removed.
    - If few rows have missing values, recommend "remove".
    - If missing values are spread across many rows, recommend "impute".
    - Do not suggest invalid options.

    IMPORTANT: If mode is "impute", BOTH categorical AND numerical strategies CANNOT be empty.
    - If mode is not "impute", categorical and numerical strategy must be empty.

    If a change is suggested that does not make sense for the dataset's features: 
    - In "warning" specify the choice(s) that are not possible, or do not make sense for the dataset.
    - In "reason" briefly specify what would be a better fit and why.

    Return valid JSON only with this structure:
    {{
    "options": [
        {{
        "id": "option_1",
        "mode": "remove",
        "imputation_method": null,
        "categorical_strategy": "most_frequent",
        "numerical_strategy": "mean",
        "reason": "Brief explanation framed by the dataset's information."
        }}
    ]
    }}

    Give 1 to 3 options.
    Provide at least one valid revision option. The options list must not be empty.
    """)
