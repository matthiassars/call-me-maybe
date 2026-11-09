from collections.abc import Sequence

import llm_sdk


from .function_definition import FunctionDefinition


class Small_LLM_Model(llm_sdk.Small_LLM_Model):
    def __init__(self, functions: list[FunctionDefinition]) -> None:
        super().__init__(model_name="Qwen/Qwen3-0.6B")

        print()
        print("Vocabulary file:", self.get_path_to_vocab_file())
        print("Merges file:", self.get_path_to_merges_file())
        print("Tokenizer file:", self.get_path_to_tokenizer_file())

        self.vocab_size = len(self.get_logits([0]))

        self.functions: list[FunctionDefinition] = functions

        self.boolean_ids: set[tuple[int, ...]] = (
            self.encode(b) for b in ("false", "true")
        )

        self.system_message_ids: list[int] = self.encode(
            "<|im_start|>system\n"
            "You are a function-calling assistant. "
            "Given a user request, "
            "choose the best function from the list below"
            "and extract its arguments. "
            "Respond with only a JSON object:\n"
            '{"prompt":"<user prompt>",'
            '"name":"<function name>",'
            '"parameters":{<argument>:<value>,...}}\n'
            "Available functions:\n"
            + "\n".join(f'- "{f.name}": {f.description} ' for f in functions)
            + "\n"
            "<|im_end|>\n"
        )

    def encode(self, text: str) -> tuple[int, ...]:
        return tuple(map(int, super().encode(text)[0]))

    def get_logits(self, ids: Sequence[int]) -> list[float]:
        return self.get_logits_from_input_ids(ids)
