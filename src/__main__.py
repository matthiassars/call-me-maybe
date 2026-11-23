import sys
import json
from argparse import ArgumentParser
from pathlib import Path
from typing import TypeVar

from pydantic import ValidationError, TypeAdapter

from .prompts import Prompts
from .function_definition import FunctionDefinitions
from .function_calling_model import FunctionCallingModel
from .function_call_generator import generate_jsons

T = TypeVar("T")


def load(type_adapter: TypeAdapter[T], path: str) -> T | None:
    """Read a JSON file and validate it. Print errors to stderr, return None
    on failure."""
    try:
        with open(path, "r") as f:
            return type_adapter.validate_json(f.read())
    except OSError as e:
        print(e, file=sys.stderr)
    except ValidationError as e:
        print(f"Validation error in '{path}':", file=sys.stderr)
        for er in e.errors():
            if er["loc"] and isinstance(loc := er["loc"][-1], str):
                print(f'"{loc}": ', end="", file=sys.stderr)
            print(er["msg"], file=sys.stderr)
    return None


def main() -> int:
    """Generate function calls for a file of prompts and write them as JSON.

    Parse the command-line arguments, load the function definitions and the
    prompts, and write the generated function calls to the output file.
    Errors are reported on stderr.

    Returns:
        0 on success, 1 if an error occurred.
    """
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
        "-v", "--verbose",
        type=int,
        default=0,
        metavar="<n>",
        help="show the tokens with the highest n logits"
    )
    arg_parser.add_argument(
        "-t", "--test",
        action="store_true",
        help="test the program with randomized tokens",
    )
    args = arg_parser.parse_args()

    functions = load(FunctionDefinitions, args.functions_definition)
    prompts = load(Prompts, args.input)
    if functions is None or prompts is None:
        return 1

    try:
        llm = FunctionCallingModel(functions)
        json_data = ("[" + ",".join(
            generate_jsons(llm, prompts, args.test, args.verbose)
        ) + "]")
    except (OSError, RuntimeError, MemoryError) as e:
        print(e, file=sys.stderr)

    try:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as output_file:
            json.dump(
                json.loads(json_data), output_file,
                indent=4, ensure_ascii=False
            )
    except OSError as e:
        print()
        print(e, file=sys.stderr)
        return 1

    print()
    print("Function calls written to", output_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
