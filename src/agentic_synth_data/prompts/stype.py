from textwrap import dedent
from typing import Any

from agentic_synth_data.prompts.system import JSON_OUTPUT_INSTRUCTION


def stype_prompt(column_profiles:dict[str, dict[str, Any]]) -> str:
    """Create prompt for semantic type inference."""
    return dedent(f"""
    Current step: Infer the semantic type of each dataframe column based on its profile.

    Each column profile contains its Python data type, a sample of unique non-null values, and its 
    cardinality.

    Allowed semantic types:
    - Float
    - Integer
    - Boolean
    - Categorical
    - Ordinal

    Column profiles:
    {column_profiles}

    Rules:
    - If Python data type is float64, it contains at least one value with a non-zero decimal.
    - Numerical codes may represent categorical, ordinal, or Boolean values.
    - Assign Ordinal only when a meaningful ordering can reasonably be inferred.
    - The JSON keys must exactly match the provided column names.
    - Every column must appear exactly once.

    {JSON_OUTPUT_INSTRUCTION}
    {{
        "COLUMN_NAME": "SEMANTIC_TYPE,
    }}
    """)
