import sys
import json
import warnings
from argparse import ArgumentParser
from pathlib import Path

from pydantic import ValidationError

from .function_calling_model import FunctionCallingModel
from .input_data import InputData
from .function_definition import FunctionDefinitions
from .function_call_generator import FunctionCallGenerator


def main() -> int:
    try:
        arg_parser = ArgumentParser(
            prog=__package__,
            description="Translate natural language prompts "
            "into function calls in JSON format",
        )
        arg_parser.add_argument(
            "-f",
            "--functions_definition",
            default="data/input/functions_definition.json",
            metavar="<function_definition_file>",
            help="Path to the function definitions JSON file.",
        )
        arg_parser.add_argument(
            "-i",
            "--input",
            default="data/input/function_calling_tests.json",
            metavar="<input_file>",
            help="Path to the prompts JSON input file.",
        )
        arg_parser.add_argument(
            "-o",
            "--output",
            default="data/output/function_calls.json",
            metavar="<output_file>",
            help="Path to the output JSON file.",
        )
        arg_parser.add_argument(
            "-t",
            "--test",
            action="store_true",
            help="Test the program with randomized tokens",
        )
        args = arg_parser.parse_args()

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

            # warnings.filterwarnings("ignore",
            #                         message="*unauthenticated requests*")
            llm = FunctionCallingModel(functions)

            jsons: list[str] = []
            for i, prompt in enumerate(input_data):
                print()
                print(f"prompt {i + 1} of {len(input_data)}:")
                print(prompt.prompt)

                function_call_generator = FunctionCallGenerator(
                    llm, prompt.prompt, args.test)
                jsons.append(function_call_generator.generate_json())
                print()
            output_file.write(json.dumps(json.loads(
                "[" + ",".join(jsons) + "]"),
                indent=4, ensure_ascii=False))

        print()
        print("Function calls written to", output_path)

        return 0

    except ValidationError as e:
        for er in e.errors(include_url=False):
            if er["loc"]:
                print(er["loc"][-1], end=": ")
            print(er["msg"])
    except Exception as e:
        print(e)
    return 1


if __name__ == "__main__":
    sys.exit(main())
