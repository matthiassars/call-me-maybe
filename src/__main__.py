import sys
from argparse import ArgumentParser
from pathlib import Path
import json

from .function_calling_model import FunctionCallingModel
from .input_data import InputData
from .function_definition import FunctionDefinitions
from .function_call_json_generator import FunctionCallJsonGenerator


def main() -> int:
    arg_parser = ArgumentParser(
        prog=__package__,
        description="Translate natural language prompts into function calls "
        "in JSON format",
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
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with (
            open(args.functions_definition, "r") as functions_file,
            open(args.input, "r") as input_file,
            open(args.output, "w") as output_file,
        ):
            functions = FunctionDefinitions.validate_json(
                functions_file.read()
            )
            input_data = InputData.validate_json(input_file.read())

            # input_data = [input_data[i] for i in [2, 3, 4, 5, 8, 9, 10]]

            llm = FunctionCallingModel(functions)

            json_data: str = "["
            for i, item in enumerate(input_data):
                print()
                print(
                    f"processing prompt {i + 1} of {len(input_data)}:",
                )

                json_generator = FunctionCallJsonGenerator(
                    llm, item.prompt, functions
                )
                json_data += json_generator.generate()
                if i < len(input_data) - 1:
                    json_data += ","
                print()
            json_data += "]"
            try:
                json_data = json.dumps(
                    json.loads(json_data), indent=4, ensure_ascii=False
                )
            except Exception:
                import traceback

                traceback.print_exc()
            output_file.write(json_data)

        print()
        print("Function calls written to", output_path)

        return 0

    except Exception as e:
        # print(e)
        import traceback

        traceback.print_exc()
        return 1


if __name__ == "__main__":
    sys.exit(main())
