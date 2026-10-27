import sys
import json
from argparse import ArgumentParser
from pathlib import Path

from llm_sdk import Small_LLM_Model
import torch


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
            functions = json.load(functions_file)
            input_data = json.load(input_file)

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as output_file:
            output_file.write("{}")

        # Loads Qwen/Qwen3-0.6B by default;
        # device is auto-selected (mps > cuda > cpu)
        model = Small_LLM_Model()

        for item in input_data:
            prompt = item["prompt"]
            print(prompt)

            ids = model.encode(prompt)[0].tolist()

            for _ in range(5):
                logits = model.get_logits_from_input_ids(ids)
                next_id = int(torch.tensor(logits).argmax())
                ids.append(next_id)
                if next_id == model._tokenizer.eos_token_id:
                    break

            print(model.decode(ids))

        return 0

    except Exception as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
