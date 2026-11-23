from typing import Annotated, Literal
from pydantic import (
    BaseModel, StringConstraints, TypeAdapter, AfterValidator, ConfigDict,
    Field
)

VariableName = Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_]*$")]


class TypeSpec(BaseModel):
    """Specification of a parameter or return value type."""

    type: Literal["integer", "number", "string", "boolean"]


ParameterDefinition = dict[VariableName, TypeSpec]


class FunctionDefinition(BaseModel):
    """Definition of a callable function: its name, description, parameter
    types and return type.
    """

    model_config = ConfigDict(frozen=True)

    name: VariableName
    description: str
    parameters: ParameterDefinition
    returns: TypeSpec


def _unique_names(
    functions: list[FunctionDefinition]
) -> list[FunctionDefinition]:
    """Return the function definitions unchanged, or raise ValueError if any
    function name occurs more than once.
    """
    names = [d.name for d in functions]
    duplicates = {n for n in names if names.count(n) > 1}
    if duplicates:
        raise ValueError(f"duplicate function names: {sorted(duplicates)}")
    return functions


FunctionDefinitions = TypeAdapter(
    Annotated[
        list[FunctionDefinition],
        Field(min_length=1),
        AfterValidator(_unique_names),
    ]
)
