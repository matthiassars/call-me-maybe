import sys
from argparse import ArgumentParser
from pathlib import Path

from llm_sdk.llm_sdk import Small_LLM_Model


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

        # Loads Qwen/Qwen3-0.6B by default;
        # device is auto-selected (mps > cuda > cpu)
        model = Small_LLM_Model()

        # Text -> token ids (shape [1, seq_len] tensor)
        ids = model.encode("Hello, world!")
        print(ids)

        # Token ids -> text
        print(model.decode(ids))

        # Next-token logits (list[float], one per vocab entry)
        # Note: this method takes a plain list[int], not a tensor
        logits = model.get_logits_from_input_ids(ids[0].tolist())
        next_id = max(
            range(len(logits)), key=logits.__getitem__
        )  # greedy pick
        print(model.decode([next_id]))

        # Paths to tokenizer files (downloaded from the HF hub if needed)
        print(model.get_path_to_vocab_file())
        print(model.get_path_to_merges_file())
        print(model.get_path_to_tokenizer_file())

        return 0

    except Exception as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
