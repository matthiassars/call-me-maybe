import sys
from argparse import ArgumentParser
from pathlib import Path

from pydantic import TypeAdapter

from llm_sdk import Small_LLM_Model
import torch

from .input_data import InputData
from .function_definition import FunctionDefinition


def main() -> int:
    arg_parser = ArgumentParser(
        prog=__package__,
        description="Find drone routes for the given map file. "
        "See README.md for more details.",
    )
    arg_parser.add_argument(
        "-f",
        "--functions_definition",
        default="data/input/functions_definition.json",
        metavar="<function_definition_file>",
        help="Path to the function definition file.",
    )
    arg_parser.add_argument(
        "-i",
        "--input",
        default="data/input/function_calling_tests.json",
        metavar="<input_file>",
        help="Path to the input file.",
    )
    arg_parser.add_argument(
        "-o",
        "--output",
        default="data/output/function_calls.json",
        metavar="<output_file>",
        help="Path to the output file.",
    )
    args = arg_parser.parse_args()

    try:
        with (
            open(args.functions_definition, "r") as functions_file,
            open(args.input, "r") as input_file,
        ):
            functions = TypeAdapter(list[FunctionDefinition]).validate_json(
                functions_file.read()
            )
            input_data = TypeAdapter(list[InputData]).validate_json(
                input_file.read()
            )

        model = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")

        for item in input_data:
            print(item.prompt)

            ids = model.encode(item.prompt)[0].tolist()

            for _ in range(5):
                logits = model.get_logits_from_input_ids(ids)
                next_id = int(torch.tensor(logits).argmax())
                ids.append(next_id)
                if next_id == model._tokenizer.eos_token_id:
                    break

            print(model.decode(ids))

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as output_file:
            output_file.write("{}")

        return 0

    except Exception as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
