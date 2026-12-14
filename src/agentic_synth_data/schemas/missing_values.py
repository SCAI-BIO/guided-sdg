from collections.abc import Hashable
from typing import Literal, Self

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, model_validator

from agentic_synth_data.utils import CategoricalChoice, NumericalChoice


class MissingRevisionOption(BaseModel):
    """Proposed missing value handling strategy for workflow revision."""
    id: str # ID for the specific revision option
    mode: Literal["remove", "impute",]
    imputation_method: Literal["SimpleImputer"] | None = None
    categorical_strategy: CategoricalChoice | None = None
    numerical_strategy: NumericalChoice | None = None
    reason: str


    @model_validator(mode="after")
    def validate_imputation_strategies(self) -> Self:
        """Require both imputation strategies when imputation is selected."""
        if self.mode == "impute":
            if self.numerical_strategy is None or self.categorical_strategy is None:
                raise ValueError(
                    "Both numerical_strategy and categorical_strategy must "
                    "be specified when mode is 'impute'."
                )

        return self


class MissingRevisionPlan(BaseModel):
    """Contains proposed missing value handling revisions."""
    options: list[MissingRevisionOption]


class MissingHandling(BaseModel):
    """Structured LLM recommendation for handling missing values."""
    mode: str
    imputation_method: str | None = None
    categorical_strategy: CategoricalChoice | None = None
    numerical_strategy: NumericalChoice | None = None
    warning: list[str] = Field(default_factory=list)
    rationale: str


    @model_validator(mode="after")
    def validate_imputation_strategies(self) -> Self:
        """Require both imputation strategies when imputation is selected."""
        if self.mode == "impute":
            if self.numerical_strategy is None or self.categorical_strategy is None:
                raise ValueError(
                    "Both numerical_strategy and categorical_strategy must "
                    "be specified when mode is 'impute'."
                )

        return self


class MissingPrecheckReport(BaseModel):
    """Stores missing value marker detection and replacement results, including the
    resulting dataframe, detected markers and their frequencies, and replaced markers.
    """
    model_config = ConfigDict(arbitrary_types_allowed=True) # Allow pd.DataFrame type
    df: pd.DataFrame
    has_missing_markers: bool
    detected_markers: dict[Hashable, int] = Field(default_factory=dict)
    replaced_markers: list[Hashable] = Field(default_factory=list)
