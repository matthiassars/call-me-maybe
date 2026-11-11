from typing import Annotated, Literal
from pydantic import (BaseModel, StringConstraints, TypeAdapter,
                      AfterValidator, Field)

VariableName = Annotated[str, StringConstraints(pattern=r"^[a-z_][a-z0-9_]*$")]


class TypeSpec(BaseModel):
    type: Literal["number", "string", "boolean"]


ParameterDefinition = dict[VariableName, TypeSpec]


class FunctionDefinition(BaseModel):
    name: VariableName
    description: str
    parameters: ParameterDefinition
    returns: TypeSpec

    def __hash__(self) -> int:
        return hash(self.name)


def _unique_names(
        functions: list[FunctionDefinition]) -> list[FunctionDefinition]:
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
