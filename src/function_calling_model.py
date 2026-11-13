from collections.abc import Sequence

from llm_sdk import Small_LLM_Model

from .function_definition import FunctionDefinition
from .json_validator import is_valid_json


class FunctionCallingModel(Small_LLM_Model):
    def __init__(self, functions: list[FunctionDefinition]) -> None:
        self.functions: list[FunctionDefinition] = functions

        print("Available functions:")
        for f in functions:
            print(f'    "{f.name}"')
        print()

        system_message = (
            "<|im_start|>system\n"
            "Given a user request, "
            "choose the best function from the list below "
            "and extract its arguments. "
            "Respond with only a JSON object:\n"
            '{"prompt":"<user prompt>",'
            '"name":"<function name>",'
            '"parameters":{<parameter>:<value>,...}}\n'
            "Available functions:\n"
        )
        for f in functions:
            system_message += f'- "{f.name}": {f.description}'
            if f.parameters:
                system_message += " Parameters: " + ", ".join(
                    f'"{name}" ({type.type})'
                    for name, type in f.parameters.items()
                ) + "\n"
        system_message += (
            "\n"
            "<|im_end|>\n"
        )

        super().__init__(model_name="Qwen/Qwen3-0.6B")

        print()
        print("Vocabulary file:", self.get_path_to_vocab_file())
        print("Merges file:", self.get_path_to_merges_file())
        print("Tokenizer file:", self.get_path_to_tokenizer_file())

        self.vocab_size = len(self.get_logits([0]))

        self.function_name_ids = {
            self.encode(f.name) + self.encode('","') for f in functions
        }
        self.string_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]))
            and (is_valid_json(f'"{s}"') or s.startswith('"'))
        }
        self.number_closing_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id])) and s[0] in ",} "
        }
        self.boolean_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]))
            and ("true".startswith(s) or "false".startswith(s))
        }
        self.system_message_ids = self.encode(system_message)

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(map(int, super().encode(text)[0]))

    def decode(self, ids: Sequence[int]) -> str:
        return super().decode(ids)

    def get_logits(self, ids: Sequence[int]) -> list[float]:
        return self.get_logits_from_input_ids(list(ids))
