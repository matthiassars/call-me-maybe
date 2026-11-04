from llm_sdk import Small_LLM_Model

from .function_definition import FunctionDefinition


class ConstrainedLLM:
    def __init__(self, functions: list[FunctionDefinition]) -> None:
        self.llm = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")
        vocab_size = len(self.get_logits([0]))
        self.token_text: list[str] = [
            self.llm.decode([i]) for i in range(vocab_size)
        ]
        self.string_ok_ids = [
            id
            for id in range(vocab_size)
            if (
                bool(self.token_text[id])
                and '"' not in self.token_text[id][:-1]
                and "\\" not in self.token_text[id]
                and not (
                    self.token_text[id][0] == "<"
                    and self.token_text[id][-1] == ">"
                )
                and self.token_text[id].isascii()
            )
        ]
        self.number_ok_ids = [
            id
            for id in range(vocab_size)
            if (
                bool(self.token_text[id])
                and self.token_text[id].isascii()
                and (
                    self.token_text[id].isdigit()
                    or (
                        self.token_text[id]
                        in ["+", "-", ".", "e", "E", ",", "}"]
                    )
                )
            )
        ]
        self.name_ok_ids = [
            id
            for id in self.string_ok_ids
            if any(self.token_text[id] in (f.name + '"') for f in functions)
        ]
        self.quot_id = self.encode('"')[0]
        self.comma_id = self.encode(",")[0]

        print()
        print("Vocab file:", self.llm.get_path_to_vocab_file())
        print("Merges file:", self.llm.get_path_to_merges_file())
        print("Tokenizer file:", self.llm.get_path_to_tokenizer_file())
        # print("-" * 20, "string OK:", "-" * 20)
        # print(", ".join(f'"{self.token_text[i]}"' for i in self.string_ok_ids))
        # print("-" * 20, "number OK:", "-" * 20)
        # print(", ".join(f'"{self.token_text[i]}"' for i in self.number_ok_ids))
        # print("-" * 20, "name OK:", "-" * 20)
        # print(", ".join(f'"{self.token_text[i]}"' for i in self.name_ok_ids))

    def encode(self, text: str) -> list[int]:
        return self.llm.encode(text)[0].tolist()

    def decode(self, ids: list[int]) -> str:
        return self.llm.decode(ids)

    def get_logits(self, ids: list[int]):
        return self.llm.get_logits_from_input_ids(ids)
