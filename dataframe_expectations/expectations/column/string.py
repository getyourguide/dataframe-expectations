from typing import List, Optional

from dataframe_expectations.core.pyspark_utils import get_pyspark_functions
from dataframe_expectations.core.polars_utils import get_polars_functions

from dataframe_expectations.core.column_expectation import (
    DataFrameColumnExpectation,
)
from dataframe_expectations.core.types import (
    ExpectationCategory,
    ExpectationSubcategory,
)
from dataframe_expectations.registry import register_expectation
from dataframe_expectations.core.utils import requires_params

# F is a module-level proxy: returns real pyspark.sql.functions when pyspark is installed,
# or _MissingPySparkFunctions otherwise. Lambdas capture F lazily, so no pyspark import
# occurs at module load / test collection time.
F_PYSPARK = get_pyspark_functions()
F_POLARS = get_polars_functions()


@register_expectation(
    "ExpectationStringContains",
    pydoc="Check if the values in a string column contain a specified substring",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "substring": "The substring to search for",
    },
)
@requires_params("column_name", "substring", types={"column_name": str, "substring": str})
def create_expectation_string_contains(
    column_name: str, substring: str, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    substring = substring
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringContains",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[
            ~df[column_name].str.contains(substring, na=False, regex=False)
        ],
        fn_violations_pyspark=lambda df: df.filter(~F_PYSPARK.col(column_name).contains(substring)),
        fn_violations_polars=lambda df: df.filter(
            ~F_POLARS.col(column_name).str.contains(substring, literal=True)
        ),
        description=f"'{column_name}' contains '{substring}'",
        error_message=f"'{column_name}' does not contain '{substring}'.",
        tags=tags,
    )


@register_expectation(
    "ExpectationStringNotContains",
    pydoc="Check if the values in a string column do not contain a specified substring",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "substring": "The substring to search for",
    },
)
@requires_params("column_name", "substring", types={"column_name": str, "substring": str})
def create_expectation_string_not_contains(
    column_name: str, substring: str, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    substring = substring
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringNotContains",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[
            df[column_name].str.contains(substring, na=False, regex=False)
        ],
        fn_violations_pyspark=lambda df: df.filter(F_PYSPARK.col(column_name).contains(substring)),
        fn_violations_polars=lambda df: df.filter(
            F_POLARS.col(column_name).str.contains(substring, literal=True)
        ),
        description=f"'{column_name}' does not contain '{substring}'",
        error_message=f"'{column_name}' contains '{substring}'.",
        tags=tags,
    )


@register_expectation(
    "ExpectationStringStartsWith",
    pydoc="Check if the values in a string column start with a specified prefix",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "prefix": "The prefix to search for",
    },
)
@requires_params("column_name", "prefix", types={"column_name": str, "prefix": str})
def create_expectation_string_starts_with(
    column_name: str, prefix: str, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    prefix = prefix
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringStartsWith",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[~df[column_name].str.startswith(prefix, na=False)],
        fn_violations_pyspark=lambda df: df.filter(~F_PYSPARK.col(column_name).startswith(prefix)),
        fn_violations_polars=lambda df: df.filter(
            ~F_POLARS.col(column_name).str.starts_with(prefix)
        ),
        description=f"'{column_name}' starts with '{prefix}'",
        error_message=f"'{column_name}' does not start with '{prefix}'.",
        tags=tags,
    )


@register_expectation(
    "ExpectationStringEndsWith",
    pydoc="Check if the values in a string column end with a specified suffix",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "suffix": "The suffix to search for",
    },
)
@requires_params("column_name", "suffix", types={"column_name": str, "suffix": str})
def create_expectation_string_ends_with(
    column_name: str, suffix: str, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    suffix = suffix
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringEndsWith",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[~df[column_name].str.endswith(suffix, na=False)],
        fn_violations_pyspark=lambda df: df.filter(~F_PYSPARK.col(column_name).endswith(suffix)),
        fn_violations_polars=lambda df: df.filter(~F_POLARS.col(column_name).str.ends_with(suffix)),
        description=f"'{column_name}' ends with '{suffix}'",
        error_message=f"'{column_name}' does not end with '{suffix}'.",
        tags=tags,
    )


@register_expectation(
    "ExpectationStringLengthLessThan",
    pydoc="Check if the length of the values in a string column is less than a specified length",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "length": "The length that the values should be less than",
    },
)
@requires_params("column_name", "length", types={"column_name": str, "length": int})
def create_expectation_string_length_less_than(
    column_name: str, length: int, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    length = length
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringLengthLessThan",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[df[column_name].str.len() >= length],
        fn_violations_pyspark=lambda df: df.filter(F_PYSPARK.length(column_name) >= length),
        fn_violations_polars=lambda df: df.filter(
            F_POLARS.col(column_name).str.len_chars() >= length
        ),
        description=f"'{column_name}' length is less than {length}",
        error_message=f"'{column_name}' length is not less than {length}.",
        tags=tags,
    )


@register_expectation(
    "ExpectationStringLengthGreaterThan",
    pydoc="Check if the length of the values in a string column is greater than a specified length",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "length": "The length that the values should be greater than",
    },
)
@requires_params("column_name", "length", types={"column_name": str, "length": int})
def create_expectation_string_length_greater_than(
    column_name: str, length: int, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    length = length
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringLengthGreaterThan",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[df[column_name].str.len() <= length],
        fn_violations_pyspark=lambda df: df.filter(
            F_PYSPARK.length(F_PYSPARK.col(column_name)) <= length
        ),
        fn_violations_polars=lambda df: df.filter(
            F_POLARS.col(column_name).str.len_chars() <= length
        ),
        description=f"'{column_name}' length is greater than {length}",
        error_message=f"'{column_name}' length is not greater than {length}.",
        tags=tags,
    )


@register_expectation(
    "ExpectationStringLengthBetween",
    pydoc="Check if the length of the values in a string column is between two specified lengths",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "min_length": "The minimum length that the values should be",
        "max_length": "The maximum length that the values should be",
    },
)
@requires_params(
    "column_name",
    "min_length",
    "max_length",
    types={"column_name": str, "min_length": int, "max_length": int},
)
def create_expectation_string_length_between(
    column_name: str, min_length: int, max_length: int, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    min_length = min_length
    max_length = max_length
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringLengthBetween",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[
            (df[column_name].str.len() < min_length) | (df[column_name].str.len() > max_length)
        ],
        fn_violations_pyspark=lambda df: df.filter(
            (F_PYSPARK.length(F_PYSPARK.col(column_name)) < min_length)
            | (F_PYSPARK.length(F_PYSPARK.col(column_name)) > max_length)
        ),
        fn_violations_polars=lambda df: df.filter(
            (F_POLARS.col(column_name).str.len_chars() < min_length)
            | (F_POLARS.col(column_name).str.len_chars() > max_length)
        ),
        description=f"'{column_name}' length is between {min_length} and {max_length}",
        error_message=f"'{column_name}' length is not between {min_length} and {max_length}.",
        tags=tags,
    )


@register_expectation(
    "ExpectationStringLengthEquals",
    pydoc="Check if the length of the values in a string column equals a specified length",
    category=ExpectationCategory.COLUMN_EXPECTATIONS,
    subcategory=ExpectationSubcategory.STRING,
    params_doc={
        "column_name": "The name of the column to check",
        "length": "The length that the values should equal",
    },
)
@requires_params("column_name", "length", types={"column_name": str, "length": int})
def create_expectation_string_length_equals(
    column_name: str, length: int, tags: Optional[List[str]] = None
) -> DataFrameColumnExpectation:
    column_name = column_name
    length = length
    return DataFrameColumnExpectation(
        expectation_name="ExpectationStringLengthEquals",
        column_name=column_name,
        fn_violations_pandas=lambda df: df[df[column_name].str.len() != length],
        fn_violations_pyspark=lambda df: df.filter(
            F_PYSPARK.length(F_PYSPARK.col(column_name)) != length
        ),
        fn_violations_polars=lambda df: df.filter(
            F_POLARS.col(column_name).str.len_chars() != length
        ),
        description=f"'{column_name}' length equals {length}",
        error_message=f"'{column_name}' length is not equal to {length}.",
        tags=tags,
    )
