from collections.abc import Sequence

from llm_sdk import Small_LLM_Model

from .function_definition import FunctionDefinition
from .json_validator import is_valid_json_value


class FunctionCallingModel(Small_LLM_Model):
    def __init__(self, functions: list[FunctionDefinition],
                 test: bool = False) -> None:
        super().__init__(model_name="Qwen/Qwen3-0.6B")

        self.test = test

        print()
        print("Vocabulary file:", self.get_path_to_vocab_file())
        print("Merges file:", self.get_path_to_merges_file())
        print("Tokenizer file:", self.get_path_to_tokenizer_file())

        self.vocab_size = len(self.get_logits([0]))

        self.functions: list[FunctionDefinition] = functions

        self.function_name_ids = {
            self.encode(f.name) + self.encode('","') for f in functions
        }
        self._string_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]))
            and (is_valid_json_value(f'"{s}"') or s.startswith('"'))
        }
        self.number_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]))
            and s in list("0123456789-+eE.")
        }
        self.start_with_comma_or_closing_brace_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id])) and s[0] in ",}"
        }
        self.boolean_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]))
            and ("true".startswith(s) or "false".startswith(s))
        }

        self.system_message_ids = self.encode(
            "<|im_start|>system\n"
            "Given a user request, "
            "choose the best function from the list below"
            "and extract its arguments. "
            "Respond with only a JSON object:\n"
            '{"prompt":"<user prompt>",'
            '"name":"<function name>",'
            '"parameters":{<parameter>:<value>,...}}\n'
            "Available functions:\n"
            + "\n".join(f'- "{f.name}": {f.description}' for f in functions)
            + "\n"
            "<|im_end|>\n"
        )

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(map(int, super().encode(text)[0]))

    def decode(self, ids: Sequence[int]) -> str:
        return super().decode(ids)

    def get_logits(self, ids: Sequence[int]) -> list[float]:
        return self.get_logits_from_input_ids(list(ids))
