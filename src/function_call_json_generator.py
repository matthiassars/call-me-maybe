import json
import random
from collections.abc import Collection, Sequence

from .function_definition import FunctionDefinition
from .constrained_llm import ConstrainedLLM
from .json_validator import is_valid_json_value


class FunctionCallJsonGenerator:
    def __init__(
        self,
        llm: ConstrainedLLM,
        prompt: str,
        print_tokens: bool = True,
        test: bool = False,
    ) -> None:
        self._llm = llm
        self._prompt_ids = llm.encode(json.dumps(prompt)[1:-1])
        self._ids = []
        self.function: FunctionDefinition
        self._string_ids: set[int] = {
            id
            for id in range(self._llm.vocab_size)
            if bool(self._llm.decode([id]))
            and all(0x20 <= ord(c) for c in self._llm.decode([id]))
            and not (
                self._llm.decode([id]).startswith("<")
                and self._llm.decode([id]).endswith(">")
            )
        }
        self.test = test

        self._print_tokens = False
        self._ids_encode_extend(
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
        )
        for ids, f in self._llm.functions.items():
            self._ids_extend(ids)
            self._ids_encode_extend(f" ({f.description})\n")
        self._ids_encode_extend("<|im_end|>\n" "<|im_start|>user\n")
        self._ids.extend(self._prompt_ids)
        self._ids_encode_extend(
            "<|im_end|>\n" "<|im_start|>assistant\n" "<think>\n\n</think>\n\n"
        )

        self._message_len = len(self._ids)
        self._print_tokens = print_tokens

    def _ids_extend(self, ids: Sequence[int]):
        self._ids.extend(ids)
        if self._print_tokens:
            print(self._llm.decode(ids), end="", flush=True)

    def _ids_encode_extend(self, s: str):
        self._ids_extend(self._llm.encode(s))

    def _ids_extend_next(self, pool: set[int]) -> None:
        if len(pool) == 1:
            (next_id,) = pool
        elif self.test:
            next_id = random.choice(list(pool))
        else:
            logits = self._llm.get_logits(self._ids)
            next_id = max(pool, key=logits.__getitem__)
        self._ids_extend([next_id])

    def _ids_extend_autocomplete(
        self, id_lists: set[tuple[int, ...]]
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
        self._ids_encode_extend('{"prompt":"')
        self._ids_extend(self._prompt_ids)
        self._ids_encode_extend('","name":"')
        name_ids = self._ids_extend_autocomplete(self._llm.functions)
        # print(name_ids, flush=True)
        self.function = self._llm.functions[name_ids]
        self._ids_encode_extend(',"parameters":{"')
        for i, (param_name, param_type) in enumerate(
            self.function.parameters.items()
        ):
            self._ids_encode_extend(f'{param_name}":')
            closing_ch = (
                ',"' if i < len(self.function.parameters) - 1 else "}}"
            )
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
        self._ids_encode_extend('"')
        for _ in range(len(self._prompt_ids)):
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
        for _ in range(len(self._prompt_ids)):
            pool: set[int] = {
                id
                for id in self._llm.ch_ids("0123456789-+.e")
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
                self._ids_extend_next(self._llm.ch_ids("0123456789"))
            self._ids_encode_extend(closing_ch)
