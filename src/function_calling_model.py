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
            system_message += f'- "{f.name}": {f.description}\n'
        system_message += "<|im_end|>\n"

        super().__init__(model_name="Qwen/Qwen3-0.6B")

        # for s in (
        #     '{"prompt":"What is the sum of 12.345e+6 and -23.456e+7?","name":"fn_add_numbers","parameters":{"a":12.345e+6,"b":-23.456e+7}}',
        #     '{"prompt":"Reverse the string \\\"Hello\\\\tworld\\\\n\\\"","name":"fn_reverse_string","parameters":{"s":"Hello\\\\tworld\\\\n"}}',
        #     '{"prompt":"Reverse the string \\\"It\'s a beautiful day!","name":"fn_reverse_string","parameters":{"s":"It\'s a beautiful day!"}}'
        # ):
        #     print()
        #     print(f"`{s}`")
        #     print()
        #     print(" ".join(f"`{self.decode([id])}`" for id in self.encode(s)))

        self.vocab_size = len(self.get_logits([0]))

        self.function_name_ids = {
            self.encode(f.name) + self.encode('","') for f in functions
        }
        self.string_ids = {
            id for id in range(self.vocab_size)
            if (
                not (s := self.decode([id]))
                or any(is_valid_json(f'"{s[:i]}"')
                       for i in range(1, len(s) + 1))
                or s.startswith('"')
            )
        }
        self.boolean_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]).strip().lower())
            and ("true".startswith(s) or "false".startswith(s))
        }
        self.system_message_ids = self.encode(system_message)

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(map(int, super().encode(text)[0]))

    def decode(self, ids: Sequence[int]) -> str:
        return super().decode(ids)

    def get_logits(self, ids: Sequence[int]) -> list[float]:
        return self.get_logits_from_input_ids(list(ids))
