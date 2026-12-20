from textwrap import dedent

from agentic_synth_data.config import SynthesisRequest
from agentic_synth_data.prompts.system import JSON_OUTPUT_INSTRUCTION
from agentic_synth_data.schemas.agent_evaluation import AgentEval

from agentic_synth_data.schemas.privacy import AttackMetrics
from agentic_synth_data.schemas.syndat import SyndatMetrics
from agentic_synth_data.utils import SemanticTypes


def evaluation_prompt(
    request: SynthesisRequest, syndat_metrics: SyndatMetrics, attack_metrics: AttackMetrics,
) -> str:
    """Create prompt for agent to evaluate calculated fidelity and privacy risk metrics."""
    return dedent(f"""
    Evaluate the statistical fidelity and empirical privacy risk of the dataset.

    Return exactly ONE valid JSON object.
    No markdown.
    No explanation outside of JSON.

    Synthesis request:
    {request.model_dump()}

    Generator used:
    {request.generator.name}

    ============================================================================
    Fidelity evaluation
    ============================================================================

    Distribution:
    - Normalized score: {syndat_metrics.normalized_scores.distribution}
    - Jensen-Shannon Distances (per feature): {syndat_metrics.jsd}
    - Calculation warnings: {syndat_metrics.output_messages.jsd}

    Correlation:
    - Normalized score: {syndat_metrics.normalized_scores.correlation}
    - Normalized correlation difference: {syndat_metrics.norm_corr_diff}
    - Calculation warnings: {syndat_metrics.output_messages.norm_corr_diff}

    Discrimination:
    - Normalized score: {syndat_metrics.normalized_scores.discrimination}
    - Discriminator AUC: {syndat_metrics.discrim_auc}
    - Calculation warnings: {syndat_metrics.output_messages.discrim_auc}

    Fidelity interpretation:
    - Normalized scores range from 0 to 100. Higher is better.
    - Raw metrics provide more insight into the corresponding normalized scores.

    Distribution:
    - Measures preservation of marginal feature distributions.
    - Lower JSD is better (greater similarity).
    - High aggregate scores may conceal poorly modeled individual features.
    - Inspect JSD per feature to identify these features.

    Correlation:
    - Measures the preservation of pairwise feature relationships.
    - Lower normalized correlation difference is better (preserves original correlation structure.)
    - High distribution similarity does not imply good correlation preservation.
    - Correlation scores may be less informative when original dataset contains weak correlations.
    - Consider whether features were excluded from the calculation.
 
    Discrimination:
    - Measures how difficult it is for a classifier to distinguish real from synthetic data.
    - An AUC near 0.5 is desirable (random chance).
    - Discrepancies in individual features may substantially affect the discrimination score despite 
    otherwise good fidelity.
    - Do not interpret low discrimination scores alone as evidence of poor downstream utility.

    ============================================================================
    Privacy evaluation
    ============================================================================

    Singling out risk:
    - Score: {attack_metrics.singling_out}
    - Warning: {attack_metrics.output_messages.singling_out}

    Linkability risk:
    - Score: {attack_metrics.linkability}
    - Warning: {attack_metrics.output_messages.linkability}
    
    Inference risk:
    - Score: {attack_metrics.inference}
    - Warning: {attack_metrics.output_messages.inference}

    Inference risk per feature:
    {
        {
            feature: result.model_dump()
            for feature, result in attack_metrics.feature_inference.items()
        }
    }

    Privacy interpretation:
    - Risk estimates range from 0 to 1; lower is better.
    - Risk reflects excess attack success on training records relative to control records, rather 
    than absolute attack success.
    - Singling out: risk of isolating individual records. 
    - Linkability: risk of linking attributes of the same individual.
    - Inference: risk of inferring unknown attributes from known attributes.
    - Per-feature inference evaluates each feature as the secret attribute, using all remaining 
    features as auxiliary information.
    - Consider confidence intervals, calculation warnings, and assumed attacker knowledge.
    - Exclude failed evaluations and estimates that fail the baseline sanity check from quantitative 
    assessment.
    - Low empirical privacy does not guarantee privacy.

    ============================================================================
    Assessment criteria
    ============================================================================
   
    The following thresholds are workflow-defined assessment heuristics.

    Distribution:
    - average_jsd <= 0.10 strongly supports a satisfactory assessment.
    - 0.10 < average_jsd <= 0.25 may indicate a need for review.
    - average_jsd > 0.25 may indicate poor fidelity.
    - Individual features with JSD > 0.50 warrant investigation.

    Privacy:
    - Risk < 0.10: negligible risk.
    - 0.10 <= risk < 0.20: moderate risk; needs review.
    - Risk >= 0.20: high risk.
    - Consider elevated individual risks even when aggregate risk is low.
    - Failed or unreliable evaluations doe not indicate low privacy risk.
    
    Overall assessment:
    - Evaluate all metrics together; no single metric should determine the final status.
    - Consider dataset characteristics and generator suitability.
    - Consider whether privacy was explicitly prioritized.
    - Account for calculation warnings and incomplete evaluations.
    - Evaluation metrics indicate observed weaknesses but do not necessarily establish their causes.

    Problem columns:
    - Prioritize features with the highest JSD or reliable inference risk.
    - Consider JSD > 0.50 or reliable inference risk >= 0.20 as indicators of problematic features.
    - Report only the most prominent problem features rather than exhaustively listing all features 
    exceeding these thresholds.
    - Distinguish fidelity-related and privacy-related concerns in the rationale.
    - If weaknesses are widespread, describe them as dataset-wide issues rather than listing nearly 
    all features.
    - Exclude aggregate metric values from problem columns.

    ============================================================
    Revision guidance
    ============================================================
    
    Workflow steps that can be revisited:
    - Generator selection.
    - Generator parameter configuration.
    - Missing value handling.

    - Recommend revisiting a workflow step only when the metrics provide evidence that the step may 
    be contributing to observed weaknesses.
    - High JSD suggests issues with marginal distributions.
    - High JSD concentrated in columns with substantial missing values may indicate inappropriate 
    missing value handling.
    - Poor correlation preservation suggests issues with feature dependencies.
    - High discriminator AUC suggests detectable differences but should be interpreted alongside the 
    other metrics.
    - Explain which metric primarily motivated the recommendation and identify the workflow step 
    most likely to improve it.
    - Suggest the workflow step most likely to improve that issue.
    - Do not recommend revisiting a workflow step unless there is evidence in the metrics that the 
    step may be contributing to the observed weakness.
    - If all metrics are broadly acceptable, prefer preserving the current workflow configuration.
    - Recommend only generators and revision mechanisms supported by the workflow.
    - Do not recommend specific parameters or values unless their availability is explicitly 
    provided.
    - Identify potential causes without asserting unverified causal relationships or guaranteeing 
    improvements.
    - Explain which metrics motivated the recommendation and identify the workflow step most likely 
    to address the observed weaknesses.
    - If all metrics are broadly acceptable, prefer preserving the current workflow configuration.

    ============================================================
    Status guidance
    ============================================================

    Allowed status:
    - satisfactory
    - needs_review
    - not_satisfactory

    - Assign "satisfactory" when fidelity and evaluated privacy risks are broadly acceptable.
    - Isolated weaknesses, moderate privacy risks, or unreliable evaluations should generally result 
    in "needs_review".
    - Assign "not_satisfactory" when substantial fidelity weaknesses or credible privacy concerns conflict 
    with the synthesis objectives.
    - If "satisfactory", avoid recommending unnecessary revisions.

    {JSON_OUTPUT_INSTRUCTION}
    {{
        "status": "satisfactory",
        "problem_columns": [],
        "recommendation": "Define the next action; name the workflow step to revisit if needed.",
        "rationale": "Justify the status using provided metrics, generator fit, problem features."
    }}
    """)


def eval_review_prompt(agent_decision: AgentEval, response: str):
    """Create prompt for questions regarding the agent's evaluation."""
    return dedent(f"""
    Answer a question about the synthetic data evaluation.

    Your assessment:
    {agent_decision.model_dump()}

    Question: {response}

    Instructions:
    - Base your answer on the provided evaluation assessment.
    - Explain metric interpretations and recommendations where relevant.
    - Do not assume information that was not provided.
    - Acknowledge uncertainty or insufficient information.
    - Do not claim downstream utility or guaranteed privacy.
    - Answer concisely in plain text.
    """)


def attack_column_selection_prompt(stypes: SemanticTypes) -> str:
    """Create prompt for agent to assist with column selection for privacy risk evaluation."""
    return dedent(f"""
    Select appropriate auxiliary columns for linkability and inference risk, and a secret
    column for inference risk.

    Dataset columns and semantic types:
    {stypes}

    Attack scenarios:
    - Linkability: Link two sets of attributes belonging to the same individual.
    - Inference: Infer an unknown attribute using known auxiliary attributes.

    Rules:
    - Only use columns that are present in the dataset.
    - Linkability aux_cols and inference aux_cols may differ.
    - Linkability aux_cols must contain exactly two non-empty, disjoint groups.
    - Columns must be unique within each group.
    - Linkability groups may contain different numbers of columns.
    - Prefer quasi-identifiers and plausible sets of attributes available from separate data sources 
    for linkability.
    - Inference aux_cols must be a non-empty, flat list of columns.
    - Inference secret must be one column, excluded from inference aux_cols.
    - Prefer sensitive, target-like, or outcome-like secrets.
    - Prefer auxiliary attributes that could plausibly be known to an attacker
      and may be informative about the secret.
    - Justify the selection and assumed attacker knowledge in the rationale.
    - Return valid JSON only. No markdown. No additional explanation.

    {JSON_OUTPUT_INSTRUCTION}
    {{
        "linkability_aux_cols": [["col_a", "col_b"],["col_c", "col_d"]],
        "inference_aux_cols": ["col_e", "col_f", "col_g"],
        "secret": "col_h",
        "rationale": "Short explanation of the column selection."
    }}
    """)
