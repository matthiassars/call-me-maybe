from collections.abc import Sequence

from llm_sdk import Small_LLM_Model


from .function_definition import FunctionDefinition


class FunctionCallingModel(Small_LLM_Model):
    def __init__(self, functions: list[FunctionDefinition]) -> None:
        super().__init__(model_name="Qwen/Qwen3-0.6B")

        print()
        print("Vocabulary file:", self.get_path_to_vocab_file())
        print("Merges file:", self.get_path_to_merges_file())
        print("Tokenizer file:", self.get_path_to_tokenizer_file())

        self.vocab_size = len(self.get_logits([0]))

        self.functions: list[FunctionDefinition] = functions

        self.function_name_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]))
            and any(s in f.name for f in functions)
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
        self.start_with_quot_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id])) and s[0] == '"'
        }
        self.boolean_ids = {
            id for id in range(self.vocab_size)
            if (s := self.decode([id]))
            and any(b.startswith(s) or s.startswith(b)
                    for b in ("false", "true"))
        }

        self.system_message_ids = self.encode(
            "<|im_start|>system\n"
            "You are a function-calling assistant. "
            "Given a user request, "
            "choose the best function from the list below"
            "and extract its arguments. "
            "Respond with only a JSON object:\n"
            '{"prompt":"<user prompt>",'
            '"name":"<function name>",'
            '"parameters":{<parameter>:<value>,...}}\n'
            "Available functions:\n"
            + "\n".join(f'- "{f.name}": {f.description} ' for f in functions)
            + "\n"
            "<|im_end|>\n"
        )

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(map(int, super().encode(text)[0]))

    def decode(self, ids: Sequence[int]) -> str:
        return super().decode(ids)

    def get_logits(self, ids: Sequence[int]) -> list[float]:
        return self.get_logits_from_input_ids(list(ids))
