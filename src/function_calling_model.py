from collections.abc import Sequence

from llm_sdk import Small_LLM_Model

from .function_definition import FunctionDefinition
from .json_validator import is_valid_json


class FunctionCallingModel(Small_LLM_Model):
    """Wrapper for Small_LLM_Model that precomputes the sets of token IDs
    needed for constrained generation of function calls.
    """

    def __init__(self, functions: list[FunctionDefinition]) -> None:
        """Load the model and build the system message and token ID sets
        (function names, string, number and boolean tokens) for the given
        function definitions.
        """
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

        print("Vocabulary file:", self.get_path_to_vocab_file())
        print("Merges file:", self.get_path_to_merges_file())
        print("Tokenizer file:", self.get_path_to_tokenizer_file())

        self.vocab_size = len(self.get_logits([0]))

        self.function_name_ids = {
            self.encode(f.name): f for f in functions}
        self.start_with_quot_ids = {
            token_id for token_id in range(self.vocab_size)
            if self.decode([token_id]).startswith('"')
        }
        self.string_ids = {
            token_id for token_id in range(self.vocab_size)
            if (
                (s := self.decode([token_id]))
                and (
                    any(
                        is_valid_json(f'"{s[:i]}"')
                        for i in range(1, len(s) + 1)
                    )
                    or s.startswith('"')
                )
            )
        }
        self.number_cl_ids = {
            token_id for token_id in range(self.vocab_size)
            if (
                (s := self.decode([token_id]))
                and (s[0] in ",}" or s[0].isspace())
            )
        }
        self.boolean_ids = {
            token_id for token_id in range(self.vocab_size)
            if (s := self.decode([token_id]).strip().lower())
            and ("true".startswith(s) or "false".startswith(s))
        }
        self.system_message_ids = self.encode(system_message)

    def encode(self, text: str) -> tuple[int, ...]:
        """Tokenize *text* and return the token IDs as a tuple."""
        return tuple(map(int, super().encode(text)[0]))

    def decode(self, ids: Sequence[int]) -> str:
        """Decode a sequence of token IDs and return the result as a string.

        This is the inverse of encode().
        """
        return super().decode(ids)

    def get_logits(self, ids: Sequence[int]) -> list[float]:
        """Given a list of input token ids, return the logits for the next
        token as a list of floats.
        """
        return self.get_logits_from_input_ids(list(ids))
