import sys
import json
from argparse import ArgumentParser
from pathlib import Path

from pydantic import ValidationError

from .prompts import Prompts
from .function_definition import FunctionDefinitions
from .function_calling_model import FunctionCallingModel
from .function_call_generator import generate_jsons


def main() -> int:
    """Generate function calls for a file of prompts and write them as JSON.

    Parse the command-line arguments, load the function definitions and the
    prompts, and write the generated function calls to the output file.
    Errors are reported on stderr.

    Returns:
        0 on success, 1 if an error occurred.
    """
    try:
        arg_parser = ArgumentParser(
            prog=__package__,
            description="Translate natural language prompts "
            "into function calls in JSON format.",
        )
        arg_parser.add_argument(
            "-f", "--functions_definition",
            default="data/input/functions_definition.json",
            metavar="<function_definition_file>",
            help="path to the function definitions JSON file",
        )
        arg_parser.add_argument(
            "-i", "--input",
            default="data/input/function_calling_tests.json",
            metavar="<input_file>",
            help="path to the prompts JSON input file",
        )
        arg_parser.add_argument(
            "-o", "--output",
            default="data/output/function_calls.json",
            metavar="<output_file>",
            help="path to the output JSON file",
        )
        arg_parser.add_argument(
            "-t", "--test",
            action="store_true",
            help="test the program with randomized tokens",
        )
        arg_parser.add_argument(
            "-v", "--verbose",
            type=int,
            default=0,
            metavar="<n>",
            help="show the tokens with the highest n logits"
        )
        args = arg_parser.parse_args()

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        with open(args.functions_definition, "r") as func_file:
            functions = FunctionDefinitions.validate_json(func_file.read())
        with open(args.input, "r") as input_file:
            prompts = Prompts.validate_json(input_file.read())

        llm = FunctionCallingModel(functions)
        json_data = ("[" + ",".join(
            generate_jsons(llm, prompts, args.test, args.verbose)
        ) + "]")

        with open(args.output, "w") as output_file:
            json.dump(
                json.loads(json_data), output_file,
                indent=4, ensure_ascii=False
            )
            print()
            print("Function calls written to", output_path)

        return 0

    except ValidationError as e:
        for er in e.errors():
            if er["loc"] and isinstance(loc := er["loc"][-1], str):
                print(f'"{loc}": ', end="", file=sys.stderr)
            print(er["msg"], file=sys.stderr)
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(e, file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
