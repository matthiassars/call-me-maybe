from collections import UserString
from enum import Enum

from .function_definition import FunctionDefinition


class JsonItemType(Enum):
    KEY= 0
    COLON= 1
    VALUE=
    GRAMMAR= 3


class FunctionCallJson(UserString):
    def __init__(
        self, prompt: str, functions: list[FunctionDefinition]
    ) -> None:
        self = f'[{{"prompt":"{prompt}","name":"'
        self.functions: list[FunctionDefinition] = functions
        self.dict_item_type = DictItemType.VALUE
