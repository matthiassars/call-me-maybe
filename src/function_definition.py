from typing import Annotated, Literal
from pydantic import BaseModel, StringConstraints, TypeAdapter, Field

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


FunctionDefinitions = TypeAdapter(
    Annotated[list[FunctionDefinition], Field(min_length=1)]
)
