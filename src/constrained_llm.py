import json
from collections.abc import Sequence

from llm_sdk import Small_LLM_Model

from .function_definition import FunctionDefinition


class ConstrainedLLM:
    def __init__(self, functions: list[FunctionDefinition]) -> None:
        self.llm = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")
        self.vocab_size = len(self.get_logits([0]))
        self.boolean_ids: set[tuple[int, ...]] = {
            self.encode(b) for b in ["false", "true"]
        }
        self.functions: dict[tuple[int, ...], FunctionDefinition] = {
            tuple(self.encode(f'{f.name}"')): f for f in functions
        }
        # print(self.functions.keys())

        print()
        print("Vocabulary file:", self.llm.get_path_to_vocab_file())
        print("Merges file:", self.llm.get_path_to_merges_file())
        print("Tokenizer file:", self.llm.get_path_to_tokenizer_file())

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(map(int, self.llm.encode(text)[0]))

    def decode(self, ids: Sequence[int]) -> str:
        return self.llm.decode(ids)

    def get_logits(self, ids: list[int]) -> list[float]:
        return self.llm.get_logits_from_input_ids(ids)

    # def ch_ids(self, chars: str) -> set[int]:
    #     return {self.ascii_ids[c] for c in chars}
