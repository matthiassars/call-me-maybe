import json

from .function_definition import FunctionDefinition, TypeSpec
from .constrained_llm import ConstrainedLLM
from .json_validator import is_valid_json_value_prefix, is_valid_json_value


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
        self._ids_encode_extend('"parameters":{')
        for i, (param_name, param_type) in enumerate(
            function.parameters.items()
        ):
            self._ids_encode_extend(f'"{param_name}":')
            self._generate_value(
                param_type, ("," if i < len(function.parameters) - 1 else "}")
            )
            # match param_type.type:
            #     case "number":
            #         self._generate_number_value(
            #             closing_id=(self._llm.comma_id)
            #         )
            #     case "string":
            #         self._generate_string_value()
            #         if i < len(function.parameters) - 1:
            #             self._ids_encode_extend(",")
            #         else:
            #             self._ids_encode_extend("}")
            #     case _:
            #         ...
        self._ids_encode_extend("}")

        return self._llm.decode(self._ids[self._message_len :])

    def _generate_name(self) -> FunctionDefinition:
        start_idx = len(self._ids)
        while not is_valid_json_value(
            self._llm.decode(self._ids[start_idx:]), ","
        ):
            logits = self._llm.get_logits(self._ids)
            valid_ids = [
                id
                for id in range(len(logits))
                if any(
                    self._valid_name_ids(f, self._ids[start_idx:] + [id])
                    for f in self._functions
                )
            ]
            next_id = max(valid_ids, key=logits.__getitem__)
            self._ids_extend([next_id])
            self._functions = [
                f
                for f in self._functions
                if self._valid_name_ids(f, self._ids[start_idx:])
            ]
        #         # while (
        #     not self._llm.decode(self._ids[-1:]).endswith('"')
        #     or len(self._ids) == start_idx
        # ):
        #     logits = self._llm.get_logits(self._ids)
        #     valid_ids = [
        #         id
        #         for id in self._llm.name_ok_ids
        #         if any(
        #             self._valid_name_ids(f, self._ids[start_idx:] + [id])
        #             for f in self._functions
        #         )
        #     ]
        #     nxt = max(valid_ids, key=logits.__getitem__)
        #     self._ids_extend([nxt])
        #     self._functions = [
        #         f
        #         for f in self._functions
        #         if self._valid_name_ids(f, self._ids[start_idx:])
        #     ]

        return self._functions[0]

    def _valid_name_ids(self, f: FunctionDefinition, ids: list[int]) -> bool:
        return (f'"{f.name}",').startswith(self._llm.decode(ids))

    def _generate_value(self, param_type: TypeSpec, closing_ch: str) -> None:
        start_idx = len(self._ids)
        while not is_valid_json_value(
            self._llm.decode(self._ids[start_idx:]), closing_ch
        ):
            logits = self._llm.get_logits(self._ids)
            valid_ids = [
                id
                for id in range(len(logits))
                if is_valid_json_value_prefix(
                    self._llm.decode(self._ids[start_idx:] + [id]),
                    param_type,
                    closing_ch,
                )
            ]
            next_id = max(valid_ids, key=logits.__getitem__)
            self._ids_extend([next_id])
            self._functions = [
                f
                for f in self._functions
                if self._valid_name_ids(f, self._ids[start_idx:])
            ]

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
