import re

from llm_sdk import Small_LLM_Model

from .function_definition import FunctionDefinition


class ConstrainedLLM:
    def __init__(self, functions: list[FunctionDefinition]) -> None:
        self.llm = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")
        vocab_size = len(self.get_logits([0]))
        self.token_text: list[str] = [
            self.decode([i]) for i in range(vocab_size)
        ]
        self.string_ok_ids: set[int] = [
            id
            for id in range(vocab_size)
            if (
                bool(self.token_text[id])
                and all(ord(c) >= 0x20 for c in self.token_text[id])
                and not re.fullmatch(r"^<.+>", self.token_text[id])
                and '"' not in self.token_text[id][:-1]
            )
        ]
        self.number_ok_ids: set[int] = []
        for c in "0123456789+-.e,}":
            self.number_ok_ids.extend(self.encode(c))
        self.boolean_ids: set[list[int]] = [
            self.encode(b) for b in ["false", "true"]
        ]
        self.name_ids: dict[FunctionDefinition, list[int]] = {
            f: self.encode(f'"{f.name}"') for f in functions
        }

        print()
        print("Vocab file:", self.llm.get_path_to_vocab_file())
        print("Merges file:", self.llm.get_path_to_merges_file())
        print("Tokenizer file:", self.llm.get_path_to_tokenizer_file())
        print("-" * 20, "string OK:", "-" * 20)
        print(", ".join(f'"{self.token_text[i]}"' for i in self.string_ok_ids))
        print("-" * 20, "number OK:", "-" * 20)
        print(", ".join(f'"{self.token_text[i]}"' for i in self.number_ok_ids))
        print("-" * 20, "boolean:", "-" * 20)
        for lst in self.boolean_ids:
            print(
                "[",
                ", ".join(f'"{self.token_text[id]}"' for id in lst),
                "]",
                sep="",
            )
        print("-" * 20, "name:", "-" * 20)
        for f, lst in self.name_ids.items():
            print(
                f.name,
                ": [",
                ", ".join(f'"{self.token_text[id]}"' for id in lst),
                "]",
                sep="",
            )

    def encode(self, text: str) -> list[int]:
        return self.llm.encode(text)[0].tolist()

    def decode(self, ids: list[int]) -> str:
        return self.llm.decode(ids)

    def get_logits(self, ids: list[int]) -> list[float]:
        return self.llm.get_logits_from_input_ids(ids)
