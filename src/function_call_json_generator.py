import json
import random
from collections.abc import Collection, Sequence

from .small_llm_model import Small_LLM_Model
from .function_definition import FunctionDefinition
from .json_validator import is_valid_json_value


class FunctionCallJsonGenerator:
    def __init__(
        self,
        llm: Small_LLM_Model,
        prompt: str,
        print_tokens: bool = True,
        test: bool = False,
    ) -> None:

        self._llm: Small_LLM_Model = llm
        self._prompt: str = json.dumps(prompt)
        self._prompt_len: int = len(self._llm.encode(self._prompt))
        self.test: bool = test
        self.string_ids: set[int] = {
            id
            for id in range(self._llm.vocab_size)
            if (s := self._llm.decode([id]))
            and not (s.startswith("<") and s.endswith(">"))
            and ((s.isascii() and s.isprintable()) or s in self._prompt)
        }

        self._print_tokens = False
        self._ids: list[int] = list(self._llm.system_message_ids)
        self._ids_encode_extend(
            "<|im_start|>user\n" + self._prompt[1:-1] + "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )

        self._message_len: int = len(self._ids)
        self._print_tokens: bool = print_tokens

    def ch_ids(self, chars: str) -> tuple[int, ...]:
        return (self._llm.encode(c)[0] for c in chars)

    def _ids_extend(self, ids: Sequence[int]):
        self._ids.extend(ids)
        if self._print_tokens:
            print(self._llm.decode(ids), end="", flush=True)

    def _ids_encode_extend(self, s: str):
        self._ids_extend(self._llm.encode(s))

    def _next_id(self, pool: Collection[int]) -> int:
        if len(pool) == 1:
            (next_id,) = pool
        elif self.test:
            next_id = random.choice(list(pool))
        else:
            logits = self._llm.get_logits(self._ids)
            next_id = max(pool, key=logits.__getitem__)
        return next_id

    def _ids_extend_next(self, pool: Collection[int]) -> None:
        self._ids_extend([self._next_id(pool)])

    def _ids_extend_autocomplete(
        self, id_lists: Collection[tuple[int, ...]]
    ) -> tuple[int]:
        start_idx = len(self._ids)
        id_lists_set = set(id_lists)
        while len(id_lists_set) > 1:
            # print("\nid lists:", end=" ")
            # print(
            #     ", ".join(self._llm.decode(id_lst) for id_lst in id_lists_set)
            # )
            pool: set[int] = {
                int(id_lst[len(self._ids) - start_idx]) for id_lst in id_lists
            }
            # print("pool", len(pool), ":", end=" ")
            # print(", ".join(f'{id} "{self._llm.decode(id)}"' for id in pool))
            # print(pool)
            self._ids_extend_next(pool)
            id_lists_set: set[tuple[int, ...]] = {
                lst
                for lst in id_lists_set
                if lst[len(self._ids) - start_idx - 1] == self._ids[-1]
            }
        (ids,) = id_lists_set
        self._ids_extend(ids[len(self._ids) - start_idx :])
        return ids

    def generate(self) -> str:
        self._ids_encode_extend(f'"prompt":"{self._prompt}","name":"')
        functions: dict[tuple[int, ...], FunctionDefinition] = {
            self._llm.encode(f.name + '",parameters":{"'): f
            for f in self._llm.functions
        }
        name_ids = self._ids_extend_autocomplete(functions)
        f = functions[name_ids]
        for i, (param_name, param_type) in enumerate(f.parameters.items()):
            self._ids_encode_extend(
                param_name + ('":"' if param_type.type == "string" else '":')
            )
            closing_ch = '"' if param_type.type == "string" else ""
            if i == len(f.parameters) - 1:
                closing_ch += "}}"
            else:
                closing_ch += ","
                if f.parameters.values()[i + 1].type == "string":
                    closing_ch += '"'
            match param_type.type:
                case "string":
                    self._generate_string_value(closing_ch)
                case "number":
                    self._generate_number_value(closing_ch)
                case "boolean":
                    self._ids_extend_autocomplete(self._llm.boolean_ids)
                    self._ids_encode_extend(closing_ch)
        return self._llm.decode(self._ids[self._message_len :])

    def _generate_string_value(self, closing_ch: str) -> None:
        start_idx = len(self._ids)
        for _ in range(self._prompt_len):
            tail = self._llm.decode(self._ids[-2:])
            if tail.endswith("\\") and not tail.endswith("\\\\"):
                pool = {
                    id
                    for id in self._string_ids
                    if any(
                        self._llm.decode([id]).startswith(c)
                        for c in '"\\/bfnrt'
                    )
                }
            else:
                pool = {
                    id
                    for id in self._string_ids
                    if is_valid_json_value(
                        self._llm.decode(self._ids[start_idx:]) + '"'
                    )
                } | set(self._llm.encode('"'))
            self._ids_extend_next(pool)
            if is_valid_json_value(self._llm.decode(self._ids[start_idx:])):
                break
        while not is_valid_json_value(self._llm.decode(self._ids[start_idx:])):
            self._ids_encode_extend('"')
        self._ids_encode_extend(closing_ch)

    def _generate_number_value(self, closing_ch: str) -> None:
        start_idx = len(self._ids)
        for _ in range(self._prompt_len):
            pool: set[int] = {
                id
                for id in self.ch_ids("0123456789-+.e")
                if is_valid_json_value(
                    self._llm.decode(self._ids[start_idx:] + [id]) + "0"
                )
            } | {self._llm.ascii_ids[closing_ch]}
            self._ids_extend_next(pool)
            if self._llm.decode(self._ids[-1]).endswith(closing_ch):
                break
        if not self._llm.decode(self._ids[-1]).endswith(closing_ch):
            if not is_valid_json_value(
                self._llm.decode(self._ids[start_idx:])
            ):
                self._ids_extend_next(self.ch_ids("0123456789"))
            self._ids_encode_extend(closing_ch)
