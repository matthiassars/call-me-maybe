import json

from .function_definition import FunctionDefinition, TypeSpec
from .constrained_llm import ConstrainedLLM
from .json_validator import (
    is_valid_json_string_prefix,
    is_valid_json_number_prefix,
    is_valid_json_value,
)


def is_json_number(s: str) -> bool:
    try:
        json.loads(s)
        return True
    except ValueError:
        return False


class FunctionCallJsonGenerator:
    def __init__(
        self,
        llm: ConstrainedLLM,
        prompt: str,
        functions: list[FunctionDefinition],
        print_tokens=True,
    ) -> None:
        if not prompt:
            raise ValueError("empty prompt")
        self._llm = llm
        self._ids = llm.encode(
            (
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
                + ("\n".join(f"{f.name} ({f.description})" for f in functions))
                + "<|im_end|>\n"
                "<|im_start|>user\n"
            )
        )
        self._prompt = prompt
        self._prompt_ids = llm.encode(prompt)
        self._ids.extend(self._prompt_ids)
        self._ids.extend(
            llm.encode(
                "<|im_end|>\n"
                "<|im_start|>assistant\n"
                "<think>\n\n</think>\n\n"
            )
        )
        self._message_len = len(self._ids)
        self._functions = [f for f in functions]
        self._print_tokens = print_tokens

    def _ids_extend(self, ids: list[int]):
        self._ids.extend(ids)
        if self._print_tokens:
            print(
                "".join(self._llm.token_text[id] for id in ids),
                end="",
                flush=True,
            )

    def _ids_encode_extend(self, s: str):
        self._ids_extend(self._llm.encode(s))

    def generate(self) -> str:
        self._ids_extend(
            self._llm.encode(f'{{"prompt":{json.dumps(self._prompt)},"name":')
        )
        function = self._generate_name()
        self._ids_encode_extend(',"parameters":{')
        for i, (param_name, param_type) in enumerate(
            function.parameters.items()
        ):
            self._ids_encode_extend(f'"{param_name}":')
            closing_ch = "," if i < len(function.parameters) - 1 else "}"
            match param_type.type:
                case "string":
                    self._generate_string_value()
                    self._ids_encode_extend(closing_ch)
                case "number":
                    self._generate_number_value(closing_ch)
                case "boolean":
                    self._generate_boolean_value()
                    self._ids_encode_extend(closing_ch)
        self._ids_encode_extend("}")

        return self._llm.decode(self._ids[self._message_len :])

    def _generate_name(self) -> FunctionDefinition:
        start_idx = len(self._ids)
        possible_name_ids = self._llm.name_ids.copy()
        while len(possible_name_ids) > 1:
            possible_ids = {
                ids[len(self._ids) - start_idx]
                for ids in possible_name_ids.values()
            }
            if len(possible_ids) > 1:
                logits = self._llm.get_logits(self._ids)
                next_id = max(
                    [
                        ids[len(self._ids) - start_idx]
                        for ids in possible_name_ids.values()
                    ],
                    key=logits.__getitem__,
                )
                self._ids_extend([next_id])
            else:
                self._ids_extend(possible_ids)
            possible_name_ids: dict[FunctionDefinition, list[int]] = {
                f: ids
                for f, ids in possible_name_ids.items()
                if ids[len(self._ids) - start_idx - 1] == self._ids[-1]
            }
        ((f, ids),) = possible_name_ids.items()
        self._ids_extend(ids[len(self._ids) - start_idx :])

        return f

    def _generate_string_value(self) -> None:
        start_idx = len(self._ids)
        self._ids_encode_extend('"')
        while not is_valid_json_value(
            self._llm.decode(self._ids[start_idx:])
        ) and len(self._ids) < start_idx + len(self._prompt_ids):
            logits = self._llm.get_logits(self._ids)
            next_id = max(
                [
                    id
                    for id in self._llm.string_ok_ids
                    if is_valid_json_string_prefix(self._llm.decode(self._ids + id))
                ],
                key=logits.__getitem__,
            )
            self._ids_extend([next_id])
        if not is_valid_json_value(self._llm.decode(self._ids[start_idx:])):
            while not is_valid_json_value(
                self._llm.decode(self._ids[start_idx:]) + '"'
            ):
                logits = self._llm.get_logits(self._ids)
                next_id = max(
                    [
                        id
                        for id in self._llm.string_ok_ids
                        if is_valid_json_string_prefix(
                            self._llm.decode(self._ids + id)
                        )
                    ],
                    key=logits.__getitem__,
                )
                self._ids_extend([next_id])
            self._ids_encode_extend('"')

    def _generate_number_value(self, closing_ch: str) -> None:
        start_idx = len(self._ids)
        while not is_valid_json_value(
            self._llm.decode(self._ids[start_idx:]), closing_ch
        ) and len(self._ids) < start_idx + len(self._prompt_ids):
            logits = self._llm.get_logits(self._ids)
            next_id = max(
                [
                    id
                    for id in self._llm.number_ok_ids
                    if is_valid_json_number_prefix(
                        self._llm.decode(self._ids + id), closing_ch
                    )
                ],
                key=logits.__getitem__,
            )
            self._ids_extend([next_id])
        if not is_valid_json_value(self._llm.decode(self._ids[start_idx:])):
            while not is_valid_json_value(
                self._llm.decode(self._ids[start_idx:]), closing_ch
            ):
                logits = self._llm.get_logits(self._ids)
                next_id = max(
                    [
                        id
                        for id in self._llm.number_ok_ids
                        if is_valid_json_number_prefix(
                            self._llm.decode(self._ids + id), closing_ch
                        )
                    ],
                    key=logits.__getitem__,
                )
                self._ids_extend([next_id])
            self._ids_encode_extend(closing_ch)

    def _generate_bool_value(self) -> None:
        self._ids_encode_extend("false")

    # def _generate_string_value(self) -> None:
    #     start_idx = len(self._ids)
    #     while (
    #         not self._llm.decode(self._ids[-1:]).endswith('"')
    #         and len(self._ids) < start_idx + len(self._prompt_ids)
    #     ) or len(self._ids) == start_idx:
    #         logits = self._llm.get_logits(self._ids)
    #         nxt = max(self._llm.string_ok_ids, key=logits.__getitem__)
    #         self._ids_extend([nxt])
    #     if not self._llm.token_text[self._ids[-1]].endswith('"'):
    #         self._ids_extend([self._llm.quot_id])

    # def _generate_number_value(self, closing_id: int) -> None:
    #     start_idx = len(self._ids)
    #     point: bool = False
    #     while (
    #         not self._llm.decode(self._ids[-1:]).endswith('"')
    #         and len(self._ids) < start_idx + len(self._prompt_ids)
    #     ) or len(self._ids) == start_idx:
    #         logits = self._llm.get_logits(self._ids)
    #         valid_ids = [id for id in self._llm.number_ok_ids]
    #         if len(self._ids) > start_idx:
    #             valid_ids = [
    #                 id
    #                 for id in valid_ids
    #                 if "-" not in self._llm.token_text[id]
    #             ]
    #         if point:
    #             valid_ids = [
    #                 id
    #                 for id in valid_ids
    #                 if "." not in self._llm.token_text[id]
    #             ]
    #         nxt = max(self._llm.number_ok_ids, key=logits.__getitem__)
    #         if "." in self._llm.token_text[nxt]:
    #             point = True
    #         self._ids_extend([nxt])
    #     if not self._llm.token_text[self._ids[-1]].endswith('"'):
    #         self._ids_extend([self._llm.quot_id])
