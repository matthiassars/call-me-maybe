from llm_sdk import Small_LLM_Model


from .function_definition import FunctionDefinition, ParameterDefinition


def is_number(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        try:
            int(s, 0)
            return True
        except ValueError:
            return False


class FunctionCallJsonGenerator:
    def __init__(
        self,
        llm: Small_LLM_Model,
        prompt: str,
        functions: list[FunctionDefinition],
    ) -> None:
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
                f"{prompt}<|im_end|>\n"
                "<|im_start|>assistant\n"
            )
        )[0].tolist()
        self._message_len = len(self._ids)
        self._prompt = prompt
        self.quot_id = llm.encode('"')[0, 0].item()
        self.comma_id = llm.encode(",")[0, 0].item()
        self._functions = [f for f in functions]

    def generate(self) -> str:
        self._ids.extend(
            self._llm.encode(f'{{"prompt":"{self._prompt}","name":"')[
                0
            ].tolist()
        )
        function = self._generate_name()
        self._ids.extend(self._llm.encode(',"parameters":{')[0].tolist())
        for i, param in enumerate(function.parameters):
            self._ids.extend(self._llm.encode(f'"{param}":"')[0].tolist())
            # self._generate_param_value(param)
            self._ids.append(self.quot_id)
            if i < len(function.parameters) - 1:
                self._ids.append(self.comma_id)
        self._ids.extend(self._llm.encode("}}")[0].tolist())
        return self._llm.decode(self._ids[self._message_len :])

    def _generate_name(self) -> FunctionDefinition:
        start_idx = len(self._ids)
        while len(self._ids) == start_idx or not self._llm.decode(
            self._ids[-1:]
        ).endswith('"'):
            logits = self._llm.get_logits_from_input_ids(self._ids)
            prefix = self._ids[start_idx:]
            valid_ids = [
                id
                for id in range(len(logits))
                if any(
                    self._valid_name_ids(f, prefix + [id])
                    for f in self._functions
                )
            ]
            nxt = max(valid_ids, key=logits.__getitem__)
            self._ids.append(nxt)
            self._functions = [
                f
                for f in self._functions
                if self._valid_name_ids(f, self._ids[start_idx])
            ]

        return self._functions[0]

    def _valid_name_ids(self, f: FunctionDefinition, ids: list[int]) -> bool:
        return (f.name + '"').startswith(self._llm.decode(ids))

    def _generate_param_value(self) -> None:
        start_idx = len(self._ids)
        while len(self._ids) == start_idx or not self._llm.decode(
            self._ids[-1:]
        ).endswith('"'):
            logits = self._llm.get_logits_from_input_ids(self._ids)
            prefix = self._ids[start_idx:]
            valid_ids = [
                id
                for id in range(len(logits))
                if any(
                    self._valid_name_ids(f, prefix + [id])
                    for f in self._functions
                )
            ]
            nxt = max(valid_ids, key=logits.__getitem__)
            self._ids.append(nxt)
            self._functions = [
                f
                for f in self._functions
                if self._valid_name_ids(f, self._ids[start_idx])
            ]

    def _generate_param_value(
        self, param: ParameterDefinition
    ) -> FunctionDefinition: ...
