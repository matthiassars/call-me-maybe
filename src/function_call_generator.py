import json
import random
from collections.abc import Collection, Sequence
from itertools import count

from .function_definition import FunctionDefinition
from .prompts import Prompt
from .function_calling_model import FunctionCallingModel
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
        self._prompt = prompt
        self._prompt_len = len(self._llm.encode(
            json.dumps(prompt, ensure_ascii=False)))
        self.test = test
        self._string_ids = {
            id for id in range(self._llm.vocab_size)
            if (s := llm.decode([id]))
            and (is_valid_json_value(f'"{s}"') or s.startswith('"'))
        }

        self._print_tokens = False
        self._ids = list(self._llm.system_message_ids)
        self._ids_encode_extend(
            "<|im_start|>user\n" + self._prompt + "<|im_end|>\n"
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

    def generate_json(self) -> str:
        self._ids_encode_extend(
            f'{{"prompt":'
            f'{json.dumps(self._prompt, ensure_ascii=False)}'
            ',"name":"')
        f = self._generate_function_name()
        self._ids_encode_extend('","parameters":{"')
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
                    self._generate_boolean_value(closing_ch)
        return self._llm.decode(self._ids[self._message_len:])

    def _generate_function_name(self) -> FunctionDefinition:
        start_idx = len(self._ids)
        function_name_ids = self._llm.function_name_ids.copy()
        for i in count():
            pool = {ids[i] for ids in function_name_ids}
            next_id = self._next_id(pool)
            if self._llm.decode([next_id]).startswith('"'):
                return next(
                    f for f in self._llm.functions
                    if f.name == self._llm.decode(self._ids[start_idx:])
                )
            self._ids_extend([next_id])
            function_name_ids = {
                ids for ids in function_name_ids if ids[i] == next_id}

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
            id for id in self._llm.number_ids
            if (s := self._llm.decode([id])) and s in list("0123456789-")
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
            if next_id in self._llm.start_with_comma_or_closing_brace_ids:
                break
            self._ids_extend([next_id])
        if all(not self._llm.decode(self._ids[i]) in ".eE"
               for i in range(start_idx, len(self._ids))):
            closing_ch = ".0" + closing_ch
        self._ids_encode_extend(closing_ch)

    def _generate_boolean_value(self, closing_ch: str) -> None:
        next_id = self._next_id(self._llm.boolean_ids)
        match self._llm.decode([next_id])[0]:
            case "t":
                self._ids_encode_extend("true" + closing_ch)
            case "f":
                self._ids_encode_extend("false" + closing_ch)


def generate_json(llm: FunctionCallingModel, prompts: list[Prompt],
                  test: bool) -> str:
    jsons: list[str] = []
    for i, prompt in enumerate(prompts):
        print()
        print(f"prompt {i + 1} of {len(prompts)}:")
        print(f'"{prompt.prompt}"')

        function_call_generator = FunctionCallGenerator(
            llm, prompt.prompt, test)
        jsons.append(function_call_generator.generate_json())
        print()
    return json.dumps(json.loads(
        "[" + ",".join(jsons) + "]"),
        indent=4, ensure_ascii=False)
