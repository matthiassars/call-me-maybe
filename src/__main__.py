import sys
from argparse import ArgumentParser
from pathlib import Path

from llm_sdk import Small_LLM_Model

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
        llm = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")

        print()
        print("Vocab file:", llm.get_path_to_vocab_file())
        print("Merges file:", llm.get_path_to_merges_file())
        print("Tokenizer file:", llm.get_path_to_tokenizer_file())
        print()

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

            input_data[3:] = []

            output_file.write("[")
            for i, item in enumerate(input_data):
                print(
                    f"processing prompt {i + 1} of {len(input_data)}:",
                    f'"{item.prompt}"',
                )

                json_generator = FunctionCallJsonGenerator(
                    llm, item.prompt, functions
                )
                json = json_generator.generate()

                output_file.write(json)
                if i < len(input_data) - 1:
                    output_file.write(",")
            output_file.write("]")

        print()
        print("Function calls written to", output_path)

        return 0

    except Exception as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
