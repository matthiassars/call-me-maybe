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

        print("vocab file:", llm.get_path_to_vocab_file())
        print("merges file:", llm.get_path_to_merges_file())
        print("tokenizer file:", llm.get_path_to_tokenizer_file())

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
                print(f'prompt {i + 1}/{len(input_data)}: "{item.prompt}"')

                json_generator = FunctionCallJsonGenerator(
                    llm, item.prompt, functions
                )
                json = json_generator.generate()
                # for _ in range(100):
                #     logits = llm.get_logits_from_input_ids(ids)
                #     nxt = max(range(len(logits)), key=logits.__getitem__)
                #     ids.append(nxt)

                output_file.write(json)
                if i < len(input_data) - 1:
                    output_file.write(",")
            output_file.write("]")

        return 0

    except Exception as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
