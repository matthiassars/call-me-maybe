from typing import Literal
from pydantic import BaseModel, TypeAdapter

PY_TYPES = {"number": int | float, "string": str}


class TypeSpec(BaseModel):
    type: Literal["number", "string"]


class FunctionDefinition(BaseModel):
    name: str
    description: str
    parameters: dict[str, TypeSpec]
    returns: TypeSpec

FunctionDefinitions = TypeAdapter(list[FunctionDefinition])
