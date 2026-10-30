import sys
from argparse import ArgumentParser
from pathlib import Path

from llm_sdk import Small_LLM_Model

from .input_data import InputData
from .function_definition import FunctionDefinitions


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
        llm = Small_LLM_Model(model_name="Qwen/Qwen3-0.6B")
        EOS_ID = llm.encode("<|im_end|>")[0].tolist()[0]  # 151645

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

            system_message = (
                "<|im_start|>system\n"
                "You are a function-calling assistant. Given a user request, "
                "choose the best function from the list below"
                "and extract its arguments. "
                "Respond with only a JSON object:\n"
                '{"name":"<function name>",'
                '"parameters":{<argument>:<value>,...}}\n'
                "Available functions:\n"
                + ("\n".join(f"{f.name} ({f.description})" for f in functions))
                + "<|im_end|>\n"
            )

            print("vocab file:", llm.get_path_to_vocab_file())
            print("merges file:", llm.get_path_to_merges_file())
            print("tokenizer file:", llm.get_path_to_tokenizer_file())

            output_file.write("[\n")

            for item in input_data[:2]:
                message = system_message + (
                    "<|im_start|>user\n"
                    f"{item.prompt}<|im_end|>\n"
                    "<|im_start|>assistant\n"
                    "<think>\n\n</think>\n\n"
                )
                print()
                print(message)
                ids = llm.encode(message)[0].tolist()
                prompt_len = len(ids)
                for _ in range(100):
                    logits = llm.get_logits_from_input_ids(ids)
                    nxt = max(range(len(logits)), key=logits.__getitem__)
                    if nxt == EOS_ID:
                        break
                    ids.append(nxt)

                output_file.write(llm.decode(ids[prompt_len:]) + ",\n")

            output_file.write("]")

        return 0

    except Exception as e:
        print(e)
        return 1


if __name__ == "__main__":
    sys.exit(main())
