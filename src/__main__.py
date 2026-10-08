import sys
from argparse import ArgumentParser
from pathlib import Path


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
            print("functions:")
            print(functions_file.read())
            print("input:")
            print(input_file.read())

        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(args.output, "w") as output_file:
            output_file.write("{}")

    except Exception as e:
        print(e)


if __name__ == "__main__":
    sys.exit(main())
