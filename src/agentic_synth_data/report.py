from collections.abc import Hashable
from pathlib import Path
import pprint
from typing import Any

from anonymeter.stats.confidence import PrivacyRisk
import pandas as pd
from pydantic import BaseModel, Field
import streamlit as st

from agentic_synth_data.schemas.agent_evaluation import AgentEval
from agentic_synth_data.schemas.privacy import AttackMetrics
from agentic_synth_data.schemas.synthesis_request import SynthesisRequest
from agentic_synth_data.schemas.syndat import SyndatMetrics
from agentic_synth_data.utils import OUTPUT_DIR, comma_sep, format_option


class InputReport(BaseModel):
    """Initial dataset review and version for report."""
    path: str | None = None
    original_shape: tuple[int, int] | None = None
    train_shape: tuple[int, int] | None = None
    test_shape: tuple[int, int] | None = None
    prep_train_shape: tuple[int, int] | None = None
    version_id: int | None = None
    parent_version: int | None = None


    def populate(
        self,
        path: str,
        original_shape: tuple[int, int],
        version_id: int,
        parent_version: int | None = None,
    ) -> None:
        """Populate initial dataset information and workflow version."""
        self.path = path
        self.original_shape = original_shape
        self.version_id = version_id
        self.parent_version = parent_version


    def populate_split(
        self,
        train_shape: tuple[int, int],
        test_shape: tuple[int, int],
    ) -> None:
        """Record the training and testing dataset dimensions."""
        self.train_shape = train_shape
        self.test_shape = test_shape


class PrepReport(BaseModel):
    """Preparation steps and information gathered prior to generation for report."""
    missing_markers_detected: dict = Field(default_factory=dict)
    missing_markers_replaced: list[Hashable] = Field(default_factory=list)
    dtypes: dict = Field(default_factory=dict)
    stypes: dict = Field(default_factory=dict)
    split_method: str = ""
    profile: dict = Field(default_factory=dict)
    train_missing_before: int | None = None
    test_missing: int | None = None
    train_missing_after: int | None = None


    def populate_missing_markers(
        self,
        detected_markers: dict,
        replaced_markers: list[Hashable],
    ) -> None:
        """Record detected and replaced missing value markers."""
        self.missing_markers_detected = detected_markers.copy()
        self.missing_markers_replaced = replaced_markers.copy()


    def populate_dtypes(
        self,
        dtypes: dict,
        stypes: dict,
    ) -> None:
        """Record Python and semantic data types."""
        self.dtypes = dtypes.copy()
        self.stypes = stypes.copy()


    def retain_selected_features(self, selected_cols: list[str]) -> None:
        """Retain metadata for the selected features."""
        self.dtypes = {col: self.dtypes[col] for col in selected_cols}
        self.stypes = {col: self.stypes[col] for col in selected_cols}


    def populate_missing_before(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
    ) -> None:
        """Record missing value counts before missing value handling."""
        self.train_missing_before = int(train.isna().sum().sum())
        self.test_missing = int(test.isna().sum().sum())


class GenerationReport(BaseModel):
    """Information gathered from synthetic data generation for report."""
    prep_path: Path | None = None
    synth_path: Path | None = None
    synth_shape: tuple[int, int] | None = None
    params: dict[str, Any] | None = None


    def populate(
        self,
        synth_path: Path,
        synth_shape: tuple[int, int],
        params: dict[str, Any],
    ) -> None:
        """Record synthetic data generation results."""
        self.synth_path = synth_path
        self.synth_shape = synth_shape
        self.params = params.copy()


class EvalReport(BaseModel):
    """Evaluation metrics with plots comparing real and synthetic data for report."""
    attack: AttackMetrics | None = None
    syndat: SyndatMetrics | None = None
    plots: dict[str, list[Path]] = Field(default_factory=dict)


    def populate(
        self,
        syndat: SyndatMetrics,
        attack: AttackMetrics,
    ) -> None:
        """Record fidelity and privacy evaluation results."""
        self.syndat = syndat
        self.attack = attack


class ReviewReport(BaseModel):
    # TODO: After splitting, as this is, it only has the same information as AgentEval. Possibly add more regarding user input in response.
    """Agent identified input for report."""
    problem_columns: list[str] = Field(default_factory=list)
    status: str | None = None
    recommendation: str | None = None
    rationale: str | None = None
    # user_decision - finish | revise
    # additional details...
    def populate(self, agent_decision: AgentEval) -> None:
        """Record the agent's evaluation and recommendations."""
        self.problem_columns = agent_decision.problem_columns.copy()
        self.status = agent_decision.status
        self.recommendation = agent_decision.recommendation
        self.rationale = agent_decision.rationale


class UpdatePlanReport(BaseModel):
    """The plan update that was selected for a subsequent run to be included in the current report.
    """
    selected_plan_updates: dict = Field(default_factory=dict)


    def populate(self, update_plan: dict[str, Any]) -> None:
        """Record the selected workflow revisions."""
        self.selected_plan_updates = {
            key: value.copy() if key == "update_params" else value.model_dump()
            for key, value in update_plan.items()
        }


class Report(BaseModel):
    """Report of main changes made during a given workflow iteration."""
    input: InputReport = Field(default_factory=InputReport)
    prep: PrepReport = Field(default_factory=PrepReport)
    gen: GenerationReport = Field(default_factory=GenerationReport)
    evaluate: EvalReport = Field(default_factory=EvalReport)
    review: ReviewReport = Field(default_factory=ReviewReport)
    update: UpdatePlanReport = Field(default_factory=UpdatePlanReport)
    revisions: list = Field(default_factory=list)


    def populate_split(
        self,
        train: pd.DataFrame,
        test: pd.DataFrame,
        split_method: str,
    ) -> None:
        """Record the train/test split method and dataset dimensions."""
        self.input.populate_split( # pylint: disable=no-member
            train_shape=train.shape,
            test_shape=test.shape,
        )
        self.prep.split_method = split_method


    def populate_missing_after(self, prep_train: pd.DataFrame) -> None:
        """Record dataset dimensions and missing values after preprocessing."""
        self.input.prep_train_shape = prep_train.shape
        self.prep.train_missing_after = int(prep_train.isna().sum().sum())


# Note: tabulate package is required for dtype_table.to_markdown(), think if needed/alternative can be used

def _fmt(value: Any) -> str:
    """Format report values for readable output."""
    return pprint.pformat(value, sort_dicts=False)


def _missing_summary(count: int, shape: tuple[int, int]) -> str:
    """Format missing values as count, total cells, and percentage."""
    total = shape[0] * shape[1]
    percentage = f"{count / total:.2%}" if total else "N/A"
    return f"{count:,} / {total:,} ({percentage})"


def _metric_output(label: str, output: str | None) -> str:
    """Format captured metric calculation output if available."""
    return f"- **Output ({label}):** {output}" if output else ""

def _report_header(report: Report, version_id: int) -> str:
    """Create the report title and version information."""
    parent = (
        f"; parent_version_{report.input.parent_version}"
        if report.input.parent_version else ""
    )

    return f"""# SYNTHETIC DATA GENERATION REPORT
(version_{version_id}{parent})
"""


def _input_section(report: Report) -> str:
    """Create the original dataset information section."""
    assert report.input.path is not None
    assert report.input.original_shape is not None
    return f"""## Original dataset

- **Location (path):** `{report.input.path}`
- **Original shape:** {report.input.original_shape[0]} rows, 
{report.input.original_shape[1]} columns.
"""


def _missing_markers_section(report: Report) -> str:
    """Create the missing value marker detection section."""
    if not report.prep.missing_markers_detected:
        return ""

    return f"""### Missing value marker detection

**Detected markers:**
```python
{_fmt(report.prep.missing_markers_detected)}
```

**Replaced markers:**
```python
{_fmt(report.prep.missing_markers_replaced)}
```
"""


def _dtypes_section(report: Report) -> str:
    """Create the Python and semantic data type section."""
    dtype_table = pd.DataFrame({
        "Feature": report.prep.stypes.keys(),
        "Data type": [report.prep.dtypes[col] for col in report.prep.stypes],
        "Semantic type": report.prep.stypes.values(),
    })

    return f"""### Data types

{dtype_table.to_markdown(index=False)}
"""


def _split_section(report: Report) -> str:
    """Create the train/test split information section."""
    split_method = report.prep.split_method

    if split_method == "missing_stratified":
        split_description = (
            "Stratification based on missingness was performed using the proportion of missing "
            "values per row. Rows with identical proportions were assigned to the same stratum. "
            "When stratification was infeasible, random sampling was used instead."
        )
    else:
        split_description = (
            "Random sampling was used because stratification based on missingness proportions was "
            "not feasible for the dataset."
        )

    assert report.prep.split_method is not None
    assert report.input.train_shape is not None
    assert report.input.test_shape is not None
    assert report.input.prep_train_shape is not None

    return f"""### Train/test split information

The dataset was split into training (80%) and testing (20%) subsets using a random seed of 42.

**Splitting method:** {format_option(split_method).capitalize()}

- Description: {split_description}

| Dataset | Shape |
|---|---|
| Training | {report.input.train_shape[0]} rows, {report.input.train_shape[1]} columns |
| Testing | {report.input.test_shape[0]} rows, {report.input.test_shape[1]} columns |
| Prepared training | {report.input.prep_train_shape[0]} rows, {report.input.prep_train_shape[1]} columns |

**Dataset usage:**

- **Original training:** Syndat fidelity evaluation and Anonymeter privacy evaluation.

- **Original testing:** Held-out reference for Anonymeter privacy evaluation.

- **Prepared training:** Synthetic data generation.
"""


def _profile_section(report: Report) -> str:
    """Create the training dataset profile section."""
    profile = report.prep.profile

    cardinalities = {
        col: values["n_unique"] for col, values in profile["col_nunique"].items()
    }

    highest_cardinality = sorted(
        cardinalities.items(), key=lambda item: item[1], reverse=True,
    )[:2]

    highest_cardinality_text = ", ".join(
        f"`{col}` ({count} unique values)" for col, count in highest_cardinality
    )

    assert report.input.train_shape is not None

    return f"""### Training data profile

The following characteristics were calculated from the original training subset before missing-value handling to inform generator selection.

**Dataset characteristics**

- **Features:** {report.input.train_shape[1]}

- **Highest cardinality:** {highest_cardinality_text}

**Feature cardinality**

The number of unique values per feature (cardinality):

```python
{_fmt(profile['col_nunique'])}
```

**Summary statistics for numeric values:**

```python
{_fmt(profile['num_summary'])}
```

**{profile['corr_method'].capitalize()}'s correlation for numeric features:**

```python
{_fmt(profile['num_corr'])}
```
"""


def _missing_handling_section(report: Report, request: SynthesisRequest) -> str:
    """Create the missing value handling section."""
    assert report.prep.train_missing_before is not None
    assert report.prep.train_missing_after is not None
    assert report.prep.test_missing is not None
    assert report.input.train_shape is not None
    assert report.input.prep_train_shape is not None
    assert report.input.test_shape is not None

    train_before = report.prep.train_missing_before
    train_after = report.prep.train_missing_after
    test_missing = report.prep.test_missing
    return f"""### Missing-value handling

**Selected method:** {request.missing_values.mode}

| Dataset | Missing values |
|---|---|
| Train (before handling) | {_missing_summary(train_before, report.input.train_shape)} |
| Train (after handling) | {_missing_summary(train_after, report.input.prep_train_shape)} |
| Test (untreated) | {_missing_summary(test_missing, report.input.test_shape)} |

**Total remaining in prepared training:** {train_after:,} missing values.

**Note:** Missing-value handling was applied only to the training dataset. The original testing dataset was retained for privacy evaluation.
"""


def _preprocessing_section(report: Report, request: SynthesisRequest) -> str:
    """Assemble the preprocessing section of the report."""
    sections = [
        "## Preprocessing",
        _missing_markers_section(report),
        _dtypes_section(report),
        _split_section(report),
        _profile_section(report),
        _missing_handling_section(report, request),
    ]

    return "\n\n".join(section.strip() for section in sections if section)


def _generation_section(report: Report, request: SynthesisRequest) -> str:
    """Create the synthetic data generation section."""
    assert report.gen.prep_path is not None
    assert report.gen.synth_path is not None
    assert report.gen.synth_shape is not None
    return f"""## Synthetic data generation

**Chosen generator:** {request.generator.name}

**Parameters:** {report.gen.params}

**Prepared dataset path:** `{report.gen.prep_path}`

**Synthetic dataset path:** `{report.gen.synth_path}`

**Synthetic shape:** {report.gen.synth_shape[0]} rows, {report.gen.synth_shape[1]} columns.
"""


def _fidelity_section(report: Report) -> str:
    """Create the statistical fidelity evaluation section."""
    syndat = report.evaluate.syndat

    assert syndat is not None

    output = syndat.output_messages

    assert syndat is not None

    return f"""### Statistical fidelity (Syndat)

**Jensen-Shannon Distance:**
```python
{_fmt(syndat.jsd)}
```
{_metric_output("Jensen-Shannon Distance", output.jsd)}

**Normalized correlation difference:** {syndat.norm_corr_diff}

{_metric_output("Normalized correlation difference", output.norm_corr_diff)}

**Discriminator AUC:** {syndat.discrim_auc}

{_metric_output("Discriminator AUC", output.discrim_auc)}
"""


def _privacy_metric(label: str, risk: PrivacyRisk | None, output: str | None) -> str:
    """Format an individual privacy risk estimate and its confidence interval."""
    if risk is None:
        return f"""**{label}:** N/A

{_metric_output(label, output)}
"""

    return f"""**{label}:** {round(risk.value, 4)}
- **Confidence interval:** {round(risk.ci[0], 4)} – {round(risk.ci[1], 4)}

{_metric_output(label, output)}
"""


def _privacy_section(report: Report) -> str:
    """Create the empirical privacy risk evaluation section."""
    attack = report.evaluate.attack

    assert attack is not None

    output = attack.output_messages

    sections = [
        "### Empirical privacy risk (Anonymeter)",
        _privacy_metric("Singling out risk", attack.singling_out, output.singling_out),
        _privacy_metric("Inference risk", attack.inference, output.inference),
        _privacy_metric("Linkability risk", attack.linkability, output.linkability),
    ]

    return "\n\n".join(section.strip() for section in sections)


def _evaluation_section(report: Report) -> str:
    """Assemble the synthetic data evaluation section."""
    sections = [
        "## Synthetic data evaluation", _fidelity_section(report), _privacy_section(report),
    ]

    return "\n\n".join(section.strip() for section in sections)


def _review_section(report: Report) -> str:
    """Create the agent evaluation and recommendation section."""
    assert report.review.status is not None
    return f"""## Agent review

- **Status:** {format_option(report.review.status)}
- **Recommendation:** {report.review.recommendation}
- **Rationale behind the recommendation:** {report.review.rationale}
- **Problem columns:** {comma_sep(report.review.problem_columns)}
"""


def write_report(
    report: Report, request: SynthesisRequest, data_path: str, version_id: int,
) -> None:
    """Write a workflow report based on decisions made during the synthetic data generation process.

    Args:
        report (Report): Dictionary containing information gathered throughout the workflow steps.
        request (SynthesisRequest): Dictionary with the user's preferences.
        data_path (str): Initial path of the data (used for naming the report).
        version_id (int): Denotes the version of the workflow attempt.
    """
    data_name = Path(data_path).stem
    output_filename = f"report_{data_name}_v{version_id}.md"

    output_dir = OUTPUT_DIR / f"version_{version_id}"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / output_filename

    sections = [
        _report_header(report, version_id),
        _input_section(report),
        _preprocessing_section(report, request),
        _generation_section(report, request),
        _evaluation_section(report),
        _review_section(report),
    ]

    content = "\n\n".join(section.strip() for section in sections if section)

    with open(output_path, "w", encoding="utf-8") as f:
        f.write(content)


def display_report_ui(revision: "DataGen") -> None:
    """Display the generated report for a particular workflow version.

    Args:
        revision (DataGen): Revision workflow object.
    """
    version_id = revision.version_id
    data_name = Path(revision.data_path).stem

    path = OUTPUT_DIR / f"version_{version_id}" / f"report_{data_name}_v{version_id}.md"

    if not path.is_file():
        st.info("A report has not yet been generated for this version.")
        return

    st.markdown(path.read_text())
