from typing import Literal
from pydantic import BaseModel, TypeAdapter, Field

PY_TYPES = {"number": int | float, "string": str}


class TypeSpec(BaseModel):
    type: Literal["number", "string"]


class FunctionDefinition(BaseModel):
    name: str = Field(pattern=r"^[a-z_][a-z0-9_]*$")
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec

FunctionDefinitions = TypeAdapter(list[FunctionDefinition])
