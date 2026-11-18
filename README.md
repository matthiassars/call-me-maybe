*This project has been created as part of the 42 curriculum by msars.*

# 🤙 Call Me Maybe

## Description

Given a set of functions with their descriptions and parameter types, this program turns prompts in natural language into a function calls using a large language model (LLM): it chooses on of before mentioned functions and finds corresponding arguments.

The idea is that this increases the reliability and performance of such an LLM.

We generate these function calls in the form of a JSON using a technique called constrained decoding.

The program expects two JSON files as input: one with the function definitions and one with the prompt.

## Instructions

### Envirionment

The packages are too big for the 42 home directories. To prevent flooding them, I set the UV and Hugging Face environment variables as follows:
```
export UV_CACHE_DIR=/goinfre/$USER/uv-cache
export UV_PROJECT_ENVIRONMENT=/goinfre/$USER/myproject-venv
export UV_LINK_MODE=hardlink

export HF_HOME=/sgoinfre/goinfre/Perso/$USER/hf
```
I've added this to my `.zshrc`.

### Installing Dependencies

To install the packages, run `uv sync` or `make install`, this can take a while.

### Running

Run the program with
```
uv run python -m src [--functions_definition <function definition file>] [--input <input file>] [--output <output file>] [--verbose <n>] [--test]
```

The flags are optional. The default file paths are:
* function definition file: `data/input/functions_definition.json`,
* input file: `data/input/function_calling_tests.json`,
* output file: `data/output/function_calls.json`.

Optionally, with `--verbose` set to a value `n` > 0, the program will show the top `n` tokens with their logits (probabilities) coming from the LLM.

With the `--test` flag, the program chooses random tokens. This way one can test it produces valid JSONS indeed. [(See below.)](#testing)

The flags can be abbeviated: `-f` for `--functions-definition`, `-i` for `--input`, `-o` for `--output` and `-t` for `--test`.

The program can also be run with `make`:
```
make {run | test} [--FUNC_DEF=<function definition file>] [--INPUT=<input file>] [--OUTPUT=<output file>] [VERBOSE=<n>]
```

When running the program, one might get a warning saying; `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.` This can be silenced by forcing Hugging Face to stay offline, with
```
export HF_HUB_OFFLINE=1
```
or running it with `make`.


### Example

With a function definitions JSON file
```
[
    {
        "name": "fn_add_numbers",
        "description": "Return the sum of two numbers.",
        "parameters": {
            "a": {
                "type": "number"
            },
            "b": {
                "type": "number"
            }
        },
        "returns": {
            "type": "number"
        }
    },
    {
        "name": "fn_sort_words",
        "description": "Sort the words in a string in ascending order and return the result in a string separated by spaces.",
        "parameters": {
            "s": {
               "type": "string"
            }
        },
        "returns": {
            "type": "string"
        }
    },
    {
        "name": "fn_sort_words_reverse",
        "description": "Sort the words in a string in descending order and return the result in a string separated by spaces.",
        "parameters": {
            "s": {
               "type": "string"
            }
        },
        "returns": {
            "type": "string"
        }
    }
]
```
and an input JSON file
```
[
    {
        "prompt": "What is the sum of 3 and 4?"
    },
    {
        "prompt": "Sort the words in the string 'It's a beautiful day!' in ascending order."
    }
]
```
we get the output JSON file
```
[
    {
        "prompt": "What is the sum of 3 and 4?"
        "name": "fn_add_numbers",
        "parameters": {
            "a": 3.0,
            "b": 4.0
        }
    },
    {
        "prompt": "Sort the words in the string 'It's a beautiful day!' in ascending order."
        "name": "fn_sort_words",
        "parameters": {
            "s": "It's a beautiful day!"
        }
    }
]
```

## Algorithm

### Constrained Decoding

For the LLM, text is encoded in tokens, which can be words, parts of words, combinations of characters or single characters. The model we use here contains 151'643 of them. Given a sequence of tokens (i.e., a text), the model predicts the next token by computing logits (probabilities) for each of these tokens; the next token is then the one with the maximum logit.

Constrained encoding intervenes at this point: it restricts to tokens that can fulfill certain given constraints.

LLMs wil never give 100% accurate answers, but with this technique, you can generate results that are guaranteed to fulfill a format, such as JSON.

A second advantage is that it can dramatically improve performance speed. For each bit of text that is predetermined, we don't have to compute the logits. We only have te encode it.

### Prompt

In our program, we go through our prompts one by one. We start with encoding the following system prompt:
```
<|im_start|>system\n
Given a user request, choose the best function from the list below and extract its arguments. Respond with only a JSON object:\n
{\"prompt\":\"<user prompt>\",'\"name\":\"<function name>\",'\"parameters\":{<parameter>:<value>,...}}\n
Available functions:\n
- \"fn_add_numbers\": Return the sum of two numbers.\n
- \"fn_sort_words\": Sort the words in a string by ASCII code in ascending order and return the result as a string separated by spaces.
- \"fn_sort_words_reverse\": Sort the words in a string by ASCII code in descending order and return the result as a string separated by spaces.<|im_end|>\n
```
followed by the user prompt, for example:
```
<|im_start|>user\n
Sort the words in the string 'It's a beautiful day!' in ascending order.\n
<|im_end|>\n
<|im_start|>assistant\n
<think>\n
\n
</think>\n
\n
```
(The empty `<think>` block prevents the model to go into "thinking" mode.) Then we append the first bit of the JSON object:
```
{{"prompt":"Sort the words in the string 'It's a beautiful day!' in ascending order.","name":"
```

#### Function Name

In order to generate the functions name, we have encoded the available function names and added closing characters `","`. For our example we have:

```
{
    ("fn", "_add",  "_numbers", "\",\""),
    ("fn", "_sort", "_words",   "\",\""),
    ("fn", "_sort", "_words",   "_reverse", "\",\"")
}
```

We iterate through the token indices and get the next token for our JSON. In each step we filter for the lists of tokes that correspond to what we have.

1. For the first step, we have `{"fn"}`, only one possible token. As said above, in that case we can append it without computing logits.
2. In the next step, we have `{"_add", "_sort"}`. Given our prompt, let's assume that the model chooses the latter. We append that. We can then drop `fn_add_numbers` as a possible function, and are left with `fn_sort_words` and `fn_sort_words_reverse`.
3. In the third step we have one possible token again: `_words`. Append it.
4. Then we have the closing characters `","` and `_reverse`. Let's assume the model chooses the first. From this point we know which function we are going to work with: `fn_sort_words`.

We append the following bit of the JSON object:
```
","parameters":{"
```

#### Parameters

Since we have determined our function, we also know the parameter names and types. In our case the first (and only) parameter is `s`, which is a string. We append:
```
"s":"
```
The last `"` character would have been omitted if it were of any other type.

For each of the three parameter types we support, we have an algorithm to generate the parameter value. The algorithms have some things in common: the tokens they select for always decode to nonempty strings. Empty strings typically correspond to special tokens, and we don't need those here.

Furthermore, to prevent infinite loops, the maximum number of tokens for a value is the number of tokens in the user prompt.

When the algorithm is done, we append `","` and proceed with the next parameter, or if it's the last parameter, we append `"}}` and we're done with our JSON object. Again, the first `"` character is omitted if it is of any other type than string.

##### Strings

So, we have the opening `"`.

To generate string values, we allow tokens from the following categories.
1. Tokens `s` such that `'"' + s + '"'` is a valid JSON string. For example `hi` and `\"hi\"`, but not `"hi"`.
2. Tokens for which have a (non-empty) prefix that is in the previous category. For example: `hi`, `hi\"`, `hi\`, and `hi",` (because `hi` is a valid prefix), but not `"hi`.
3. Special tokens (which are represented by empty strings in our SDK.)
4. Tokens that start with `"`.

For these categories, we do the following:
1. Append it.
2. Append the maximum valid prefix.
3. Stop.
4. Stop.

The closing `"` is included in the step above.

##### Numbers

We create the rest of the value character by character.

For the first one we allow is any character from `0123456789-`.

For the following characters `c`, if:
* `c` is not in `0123456789-+.eE`, for example `,` or a whitespace : we stop.
* `s + c` or `s + c + "0"` is not a valid JSON number, where `s` is the string we have so far, we stop. For example

 Let `s` be the string we have so far. The tokens we allow are either:
* characters `c` (in `0123456789-+.eE`) such that either `s + c` or `s + c + "0"` is a valid JSON number. For example:
    * If we have `1`: `2`, `.` and `e` are valid, `-` is not.
    * If we have `0`: `.` is valid, `1` is not, because JSON does not allow leading zeros.
    * If we have `1.`: `2` is valid, but `.` is not.
    * If we have `1.e`: `2`, `-` and `+` are valid.
* Anything that starts with `,`, `}`, whitespace or newline, i.e. something that can close the number string.

As soon as we hit something starting from the second category (or the maximum number of tokens), we stop getting tokens and check if we have a valid JSON number. If not (for example `-`, `2.`, `2.3e`, `2.3e+`), we append a `0` to make it valid.

Finally, we check if there's a decimal point or exponential in our number. If not, we append `.0` to make it a floating point number.

##### Booleans

Our pool here consists of tokens such that `false` or `true` start with them (case insensitive): e.g. `f` or `True`. In the first case, we append `false`, in the second `true`.

#### Finally

All JSON objects are collected in a JSON array and formatted.

## Design Decisions

<!--
        for s in (
            '{"prompt":"What is the sum of 12.345e+6 and -23.456e+7?","name":"fn_add_numbers","parameters":{"a":12.345e+6,"b":-23.456e+7}}',
            '{"prompt":"Reverse the string \\\"Hello\\\\tworld\\\\n\\\"","name":"fn_reverse_string","parameters":{"s":"Hello\\\\tworld\\\\n"}}',
            '{"prompt":"Reverse the string \\\"It\'s a beautiful day!","name":"fn_reverse_string","parameters":{"s":"It\'s a beautiful day!"}}'
        ):
            print()
            print(f"`{s}`")
            print()
            print(" ".join(f"`{self.decode([id])}`" for id in self.encode(s)))
-->

`{"prompt":"What is the sum of 12.345e+6 and -23.456e+7?","name":"fn_add_numbers","parameters":{"a":12.345e+6,"b":-23.456e+7}}`

`{"` `prompt` `":"` `What` ` is` ` the` ` sum` ` of` ` ` `1` `2` `.` `3` `4` `5` `e` `+` `6` ` and` ` -` `2` `3` `.` `4` `5` `6` `e` `+` `7` `?` `","` `name` `":"` `fn` `_add` `_numbers` `","` `parameters` `":{"` `a` `":` `1` `2` `.` `3` `4` `5` `e` `+` `6` `,"` `b` `":-` `2` `3` `.` `4` `5` `6` `e` `+` `7` `}}`

`{"prompt":"Reverse the string \"Hello\\tworld\\n\"","name":"fn_reverse_string","parameters":{"s":"Hello\\tworld\\n"}}`

`{"` `prompt` `":"` `Reverse` ` the` ` string` ` \"` `Hello` `\\` `t` `world` `\\` `n` `\"` `","` `name` `":"` `fn` `_reverse` `_string` `","` `parameters` `":{"` `s` `":"` `Hello` `\\` `t` `world` `\\` `n` `"}}`

`{"prompt":"Reverse the string \"It's a beautiful day!","name":"fn_reverse_string","parameters":{"s":"It's a beautiful day!"}}`

`{"` `prompt` `":"` `Reverse` ` the` ` string` ` \"` `It` `'s` ` a` ` beautiful` ` day` `!` `","` `name` `":"` `fn` `_reverse` `_string` `","` `parameters` `":{"` `s` `":"` `It` `'s` ` a` ` beautiful` ` day` `!"` `}}`


While working on the project, I tried to balance 3 things: performance, accuracy and (a bit less important) code cleanliness.

The greatest bottle neck for performance is getting the logits, so I try to do this as little as possible. That's why the function names

## Performance

## Challenges

## Testing

### JSON Validity

You can test the validity of the JSONs the program produces with the `--test` flag. It will skip getting logits and take random tokens within the constraints that are set. The result will be nonsense, but one can check that this nonsense is a valid JSON.

### Accuracy

## Resources

* RFC 8259: STD 90: *The JavaScript Object Notation (JSON) Data Interchange Format*, https://www.rfc-editor.org/info/rfc8259/
* https://huggingface.co/Qwen/Qwen3-0.6B
* https://pydantic.dev/docs/validation/latest/get-started/

Claude was used for many tasks: setting up the working environment, helping with the LLM-SDK and with Pydantic, debugging and improving accuracy.
