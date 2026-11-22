import json
import random
import heapq
from collections.abc import Collection, Sequence
from itertools import count

from .function_definition import FunctionDefinition
from .prompts import Prompt
from .function_calling_model import FunctionCallingModel
from .json_validator import is_valid_json

C1 = 191
C2 = 255
BG_COLORS = [f"{C2};{C1};{C1}", f"{C1};{C2};{C1}", f"{C1};{C1};{C2}"]


class FunctionCallGenerator:
    """Class for turning a prompt into a function call in JSON format.
    """

    def __init__(
        self, llm: FunctionCallingModel, prompt: str,
        test: bool = False, verbosity: int = 0, print_tokens: bool = True
    ) -> None:
        self._llm = llm
        self._prompt = prompt
        self._prompt_len = len(self._llm.encode(json.dumps(prompt)))
        self._test = test

        self._print_tokens = False
        self._ids = list(self._llm.system_message_ids)
        self._ids_encode_extend(
            "<|im_start|>user\n"
            f"{self._prompt}"
            "<|im_end|>\n"
            "<|im_start|>assistant\n"
            "<think>\n\n</think>\n\n"
        )

        self._message_len: int = len(self._ids)
        self._print_tokens = print_tokens
        self._verbosity = verbosity

    def _token_col(self, col: str, token_id: int) -> str:
        """Decode a token and return it as a string with a given background
        color, using an ANSI color code.
        """
        return (
            f"\33[30;48;2;{col}m"
            + repr(self._llm.decode([token_id]))[1:-1]
            + "\33[0m"
        )

    def _print_tokens_colors(self, start_idx: int) -> None:
        """Print a part of self._ids with alternating background colors.
        """
        for i in range(start_idx, len(self._ids)):
            print(
                self._token_col(BG_COLORS[i % 2], self._ids[i]),
                end="", flush=True
            )

    def _print_top_tokens(
        self, logits: list[float], pool: Collection[int]
    ) -> None:
        """Print the most likely next tokens. The number of tokens that are
        printed is self._verbosity.
        """
        print()
        for token_id, logit in heapq.nlargest(
            self._verbosity, enumerate(logits), key=lambda x: x[1]
        ):
            print(
                "    "
                + self._token_col(BG_COLORS[2], token_id)
                + (" \u00d7  " if token_id not in pool else "    ")
                + f"{logit}"
            )
        self._print_tokens_colors(self._message_len)

    def _ids_extend(self, ids: Sequence[int]) -> None:
        """Extend the list of tokens self._ids.
        """
        for token_id in ids:
            self._ids.append(token_id)
            if self._print_tokens:
                self._print_tokens_colors(len(self._ids) - 1)

    def _ids_encode_extend(self, s: str) -> None:
        """Encode the string and append the result to self._ids.
        """
        if s:
            self._ids_extend(self._llm.encode(s))

    def _get_logits(self) -> list[float]:
        """Given the current list of token ids, return the logits for the next
        token as a list of floats.
        """
        return self._llm.get_logits(self._ids)

    def _next_id(self, pool: Collection[int]) -> int:
        """Return ID for the most likely next token.
        """
        if len(pool) == 1:
            (next_id,) = pool
        elif self._test:
            next_id = random.choice(list(pool))
        else:
            logits = self._get_logits()
            if self._verbosity > 0:
                self._print_top_tokens(logits, pool)
            next_id = max(pool, key=logits.__getitem__)
        return next_id

    def _ids_extend_next(self, pool: Collection[int]) -> None:
        """Extend self._ids with the most likely next token ID.
        """
        self._ids_extend([self._next_id(pool)])

    def generate_json(self) -> str:

        self._ids_encode_extend(
            f'{{"prompt":'
            f'{json.dumps(self._prompt, ensure_ascii=False)}'
            ',"name":"'
        )
        """Generate the function call as JSON object and return it as a string.
        """

        f = self._generate_function_name()
        if not f.parameters:
            self._ids_encode_extend('","parameters":{}}')
        else:
            self._ids_encode_extend('","parameters":{"')
            params = list(f.parameters.items())
            for i, (param_name, param_type) in enumerate(params):
                self._ids_encode_extend(param_name + (
                    '":"' if param_type.type == "string" else '":'
                ))
                s = ""
                match param_type.type:
                    case "string":
                        s = self._generate_string_value() + '"'
                    case "number":
                        self._generate_number_value()
                    case "boolean":
                        self._generate_boolean_value()
                self._ids_encode_extend(
                    s + ("}}" if i == len(params) - 1 else ',"')
                )
        return self._llm.decode(self._ids[self._message_len:])

    def _generate_function_name(self) -> FunctionDefinition:
        """Helper method for generating the function name.
        """
        function_name_ids = self._llm.function_name_ids.copy()
        for i in count():
            if len(function_name_ids) == 1:
                break
            pool = {
                ids[i] for ids in function_name_ids
                if len(ids) > i
            }
            if any(len(ids) <= i for ids in function_name_ids):
                pool |= self._llm.start_with_quot_ids
            next_id = self._next_id(pool)
            if next_id in self._llm.start_with_quot_ids:
                function_name_ids = {
                    ids: name for ids, name in function_name_ids.items()
                    if len(ids) == i
                }
                break
            else:
                self._ids_extend([next_id])
                function_name_ids = {
                    ids: name for ids, name in function_name_ids.items()
                    if len(ids) > i and ids[i] == next_id
                }
        ((ids, f),) = function_name_ids.items()
        self._ids_extend(ids[i:])
        return f

    def _generate_string_value(self) -> str:
        """Helper method for generating value of type string.
        """
        for _ in range(self._prompt_len):
            next_id = self._next_id(self._llm.string_ids)
            s = self._llm.decode([next_id])
            if is_valid_json(f'"{s}"'):
                self._ids_extend([next_id])
            else:
                for i in reversed(range(len(s))):
                    if is_valid_json(f'"{s[:i]}"'):
                        if s[i] == '"':
                            return s[:i]
                        self._ids_encode_extend(s[:i])
                        break
        return ""

    def _generate_number_value(self) -> None:
        """Helper method for generating value of type number.
        """
        s = ""
        for _ in range(self._prompt_len):
            pool = {
                self._llm.encode(c)[0] for c in "0123456789-+.eE"
                if is_valid_json(s + c) or is_valid_json(s + c + "0")
            }
            if is_valid_json(s):
                pool |= self._llm.number_cl_ids
            next_id = self._next_id(pool)
            if next_id in self._llm.number_cl_ids:
                break
            self._ids_extend([next_id])
            s += self._llm.decode([next_id])
        if not is_valid_json(s):
            self._ids_encode_extend("0")
        if all(c not in ".eE" for c in s):
            self._ids_encode_extend(".0")

    def _generate_boolean_value(self) -> None:
        """Helper method for generating value of type boolean.
        """
        next_id = self._next_id(self._llm.boolean_ids)
        s = self._llm.decode([next_id]).strip().lower()
        if s[0] == "f":
            self._ids_encode_extend("false")
        else:
            self._ids_encode_extend("true")


def generate_jsons(
    llm: FunctionCallingModel, prompts: list[Prompt],
    test: bool, verbosity: int
) -> list[str]:
    """Generate a JSON object of function calls, given a list of prompts.
    """

    jsons: list[str] = []
    for i, prompt in enumerate(prompts):
        print()
        print(f"prompt {i + 1} of {len(prompts)}:")
        print(f'"{prompt.prompt}"')

        function_call_generator = FunctionCallGenerator(
            llm, prompt.prompt, test, verbosity
        )
        jsons.append(function_call_generator.generate_json())
        print()
    return jsons
