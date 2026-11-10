import json
import random
from collections.abc import Collection, Sequence

from .function_calling_model import FunctionCallingModel
from .function_definition import FunctionDefinition
from .json_validator import is_valid_json_value

C1 = 159
C2 = 255
BG_COLORS = [
    f"{C2};{C1};{C1}",
    f"{C1};{C2};{C1}",
    f"{C1};{C1};{C2}",
]


class FunctionCallGenerator:
    def __init__(
            self, llm: FunctionCallingModel, prompt: str,
            test: bool = False, print_tokens: bool = True
    ) -> None:
        self._llm = llm
        self._prompt = json.dumps(prompt, ensure_ascii=False)
        self._prompt_len = len(self._llm.encode(self._prompt))
        self.test = test
        self._string_ids = {
            id for id in llm.nonempty_ids
            if (s := llm.decode([id]))
            and not (s.startswith("<") and s.endswith(">"))
            and ((s.isascii() and s.isprintable()) or s in self._prompt)
            and (is_valid_json_value(f'"{s}"') or s.startswith('"'))
        }

        self._print_tokens = False
        self._ids = list(self._llm.system_message_ids)
        self._ids_encode_extend(
            "<|im_start|>user\n" + self._prompt[1:-1] + "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )

        self._message_len: int = len(self._ids)
        self._print_tokens = print_tokens

    def _ids_extend(self, ids: Sequence[int]) -> None:
        for id in ids:
            self._ids.append(id)
            if self._print_tokens:
                print(
                    "\33[30;48;2;"
                    f"{BG_COLORS[len(self._ids) % len(BG_COLORS)]}m"
                    f"{self._llm.decode([id])}",
                    end="\33[0m", flush=True
                )

    def _ids_encode_extend(self, s: str) -> None:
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
    ) -> tuple[int, ...]:
        start_idx = len(self._ids)
        id_lists_set = set(id_lists)
        while len(id_lists_set) > 1:
            pool: set[int] = {
                int(id_lst[len(self._ids) - start_idx]) for id_lst in id_lists
            }
            self._ids_extend_next(pool)
            id_lists_set = {
                lst
                for lst in id_lists_set
                if lst[len(self._ids) - start_idx - 1] == self._ids[-1]
            }
        (ids,) = id_lists_set
        self._ids_extend(ids[len(self._ids) - start_idx:])
        return ids

    def generate(self) -> str:
        self._ids_encode_extend(f'{{"prompt":{self._prompt},"name":"')
        functions: dict[tuple[int, ...], FunctionDefinition] = {
            self._llm.encode(f.name + '","parameters":{"'): f
            for f in self._llm.functions
        }
        name_ids = self._ids_extend_autocomplete(functions)
        f = functions[name_ids]
        params = list(f.parameters.items())
        for i, (param_name, param_type) in enumerate(params):
            self._ids_encode_extend(
                param_name + ('":"' if param_type.type == "string" else '":')
            )
            closing_ch = '"' if param_type.type == "string" else ""
            if i == len(params) - 1:
                closing_ch += "}}"
            else:
                closing_ch += ',"'
            match param_type.type:
                case "string":
                    self._generate_string_value(closing_ch)
                case "number":
                    self._generate_number_value(closing_ch)
                case "boolean":
                    self._ids_extend_autocomplete(self._llm.boolean_ids)
                    self._ids_encode_extend(closing_ch)
        return self._llm.decode(self._ids[self._message_len:])

    def _generate_string_value(self, closing_ch: str) -> None:
        for _ in range(self._prompt_len):
            next_id = self._next_id(self._string_ids)
            if self._llm.decode([next_id]).startswith('"'):
                self._ids_encode_extend(closing_ch)
                return
            self._ids_extend([next_id])
        self._ids_encode_extend(closing_ch)

    def _generate_number_value(self, closing_ch: str) -> None:
        start_idx = len(self._ids)
        pool = {
            id for id in self._llm.nonempty_ids
            if self._llm.decode([id]) in list("0123456789-")
        }
        self._ids_extend_next(pool)
        for _ in range(self._prompt_len):
            pool = {
                id
                for id in self._llm.number_ids
                if is_valid_json_value(
                    self._llm.decode(
                        self._ids[start_idx:]
                        + [id]
                        + list(self._llm.encode("0"))
                    )
                )
            }
            if is_valid_json_value(self._llm.decode(self._ids[start_idx:])):
                pool |= self._llm.start_with_comma_or_closing_brace_ids
            next_id = self._next_id(pool)
            if self._llm.decode([next_id])[0] in ",}":
                self._ids_encode_extend(closing_ch)
                return
            self._ids_extend([next_id])
        self._ids_encode_extend(closing_ch)
