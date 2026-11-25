*This project has been created as part of the 42 curriculum by msars.*

# 🤙 Call Me Maybe

## Description

Given a set of functions with their descriptions and parameter types, this program turns prompts in natural language into function calls using a large language model (LLM): it chooses one of the functions and finds corresponding arguments.

The idea is that this increases the reliability and performance of such an LLM.

We generate these function calls as JSON using a technique called constrained decoding.

The program expects two JSON files as input: one with the function definitions and one with the prompts.

## Instructions

### Environment

The packages are too big for the 42 home directories. To prevent flooding them, I set the UV and Hugging Face environment variables as follows:
```
export UV_CACHE_DIR=/goinfre/$USER/uv-cache
export UV_PROJECT_ENVIRONMENT=/goinfre/$USER/myproject-venv
export UV_LINK_MODE=hardlink

export HF_HOME=/sgoinfre/goinfre/Perso/$USER/hf
```
I've added this to my `.zshrc`.

### Installing Dependencies

To install the packages, run `uv sync` or `make install`. This can take a while.

### Running

Run the program with
```
uv run python -m src [--functions_definition <function definition file>] [--input <input file>] [--output <output file>] [--verbose <n>] [--test]
```

The flags are optional. The default file paths are:
* function definition file: `data/input/functions_definition.json`,
* input file: `data/input/function_calling_tests.json`,
* output file: `data/output/function_calls.json`.

Optionally, with `--verbose` set to a value `n` > 0, the program will show the top `n` tokens with their logits (probabilities) coming from the LLM. Tokens that are not allowed, are marked with a `×`.

With the `--test` flag, the program chooses random tokens. This way one can test that it indeed produces valid JSON. [(See below.)](#testing)

The flags can be abbreviated: `-f` for `--functions_definition`, `-i` for `--input`, `-o` for `--output` and `-t` for `--test`.

The program can also be run with `make`:
```
make {run | test} [FUNC_DEF=<function definition file>] [INPUT=<input file>] [OUTPUT=<output file>] [VERBOSE=<n>]
```

When running the program, one might get a warning saying: `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.` This can be silenced by forcing Hugging Face to stay offline, with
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
        "name": "fn_sort_words_reversed",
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
        "prompt": "What is the sum of 3 and 4?",
        "name": "fn_add_numbers",
        "parameters": {
            "a": 3.0,
            "b": 4.0
        }
    },
    {
        "prompt": "Sort the words in the string 'It's a beautiful day!' in ascending order.",
        "name": "fn_sort_words",
        "parameters": {
            "s": "It's a beautiful day!"
        }
    }
]
```

## Algorithm

### Constrained Decoding

For the LLM, text is encoded in tokens, which can be words, parts of words, combinations of characters or single characters. The model we use here contains 151,643 of them. Given a sequence of tokens (i.e. a text), the model predicts the next token by computing logits (probabilities) for each of these tokens; the next token is then the one with the maximum logit.

Constrained decoding intervenes at this point: it restricts the choice to tokens that satisfy the given constraints.

LLMs are never 100% accurate, but with this technique, you can generate results that are guaranteed to fulfill a format, such as JSON.

A second advantage is that it can dramatically improve speed. For each bit of text that is predetermined, we don't have to compute the logits. We only have to encode it.

### Prompt

In our program, we go through our prompts one by one. We start by encoding the following system prompt:
```
<|im_start|>system\n
Given a user request, choose the best function from the list below and extract its arguments. Respond with only a JSON object:\n
{\"prompt\":\"<user prompt>\",\"name\":\"<function name>\",\"parameters\":{<parameter>:<value>,...}}\n
Available functions:\n
- \"fn_add_numbers\": Return the sum of two numbers.\n
- \"fn_sort_words\": Sort the words in a string in ascending order and return the result in a string separated by spaces.\n
- \"fn_sort_words_reversed\": Sort the words in a string in descending order and return the result in a string separated by spaces.<|im_end|>\n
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
(The empty `<think>` block prevents the model from going into "thinking" mode.) Then we append the first bit of the JSON object:
```
{"prompt":"Sort the words in the string 'It's a beautiful day!' in ascending order.","name":"
```

#### Function Name

In order to generate the function names, we encode the available function names. For our example we have:

```
{
    ("fn", "_add",  "_numbers"),
    ("fn", "_sort", "_words"),
    ("fn", "_sort", "_words", "_re", "versed")
}
```

We iterate through the token indices and get the next token for our JSON. In each step we filter for the lists of tokens that correspond to what we have.

1. For the first step, we have `{"fn"}`, only one possible token. As said above, in that case we can append it without computing logits.
2. In the next step, we have `{"_add", "_sort"}`. Given our prompt, let's assume that the model chooses the latter. We append that. We can then drop `fn_add_numbers` as a possible function, and are left with
```
{
    ("fn", "_sort", "_words"),
    ("fn", "_sort", "_words", "_re", "versed")
}
```
3. In the third step we have one possible token again: `_words`. Append it.
4. We have two possibilities now: either `_re` from `fn_sort_words_reversed`, or we're done and have `fn_sort_words`. The tokens we allow from our model are either: anything that begins with `"` (which would mark the end of the function name), or `_re`. Let's assume the model gives us `","`. From this point we know that `fn_sort_words` is the function we're going to work with.

We append the following bit of the JSON object:
```
","parameters":{"
```

#### Parameters

Since we have determined our function, we also know the parameter names and types. In our case the first (and only) parameter is `s`, which is a string. We append:
```
s":"
```
The last `"` character would have been omitted if it were of any other type than string.

For each of the four parameter types we support, `integer`, `number`, `string` and `boolean`, we have an algorithm to generate the parameter value. The algorithms have some things in common: the tokens they select for always decode to nonempty strings. Empty strings typically correspond to special tokens, and we don't need those here.

Furthermore, to prevent infinite loops, the maximum number of tokens for a value is the number of tokens in the user prompt.

When the algorithm is done, we append `","` and proceed with the next parameter, or if it's the last parameter, we append `"}}` and we're done with our JSON object. Again, the first `"` character is omitted if it is of any type other than string.

##### Strings

So, we have the opening `"`.

To generate string values, we allow tokens from the following categories:
1. Tokens `s` such that `'"' + s + '"'` is a valid JSON string. For example `hi` and `\"hi\"`, but not `"hi"`. In such a case we append the token.
2. Tokens that have a (non-empty) prefix that is in the previous category. For example: `hi`, `hi\"`, `hi\`, and `hi",` (because `hi` is a valid prefix), but not `"hi`. In such a case we append the maximum valid prefix. If the next character is `"`, we stop.
3. Tokens that start with `"`. In that case we stop.
We exclude empty / special tokens.

##### Numbers

We create number values character by character and we allow characters `c` in `0123456789-+.eE` such that either `s + c` or `s + c + "0"` is a valid JSON value, where `s` is the string we have so far. If `s` is valid, we also allow tokens that begin with `,`, `}` or a space character. If we get one of those, we stop.

For example:
* As a first character only digits and `-` are possible.
* If we have `1`: `2`, `.`, `e` and `,` are valid. `-` is not.
* If we have `0`: `.` and `,` are valid. `1` is not, because JSON does not allow leading zeros.
* If we have `1.`: `2` is valid. `,` is not.
* If we have `1e`: `2`, `-` and `+` are valid, `,` is not.

When we're done, we check if we have a valid JSON number. If not (for example `-`, `2.`, `2.3e`, `2.3e+`), we append a `0` to make it valid.

Finally, we check if there's a decimal point or exponent in our number. If not, we append `.0` to make it a floating point number.

##### Integers

Similar to numbers, but we don't allow `+`, `.`, `e` or `E`.

##### Booleans

Our pool here consists of tokens such that `false` or `true` start with them (ignoring surrounding whitespace and case): if the token is a prefix of `false` (e.g. `f`), we append `false`; if it is a prefix of `true` (e.g. <code>&nbsp;True</code>), we append `true`.

#### Finally

All JSON objects are collected in a JSON array and formatted.

## Design Decisions

### Tokens

To get a feel for the tokenizer, let's take a few function calling JSONs our program might produce and tokenize them:

<!--
        for s in (
            '{"prompt":"What is the sum of 12.345e+6 and -23.456e+7?","name":"fn_add_numbers","parameters":{"a":12.345e+6,"b":-23.456e+7}}',
            '{"prompt":"Reverse the string \\\"Hello\\\\tworld\\\\n\\\"","name":"fn_reverse_string","parameters":{"s":"Hello\\\\tworld\\\\n"}}',
            '{"prompt":"Reverse the string \\\"It\'s a beautiful day!","name":"fn_reverse_string","parameters":{"s":"It\'s a beautiful day!"}}'
        ):
            print()
            print(" ".join(f"<code>{repr(self.decode([id]))[1:-1].replace(' ', '&nbsp;')}</code>" for id in self.encode(s)))
-->

<code>{"</code> <code>prompt</code> <code>":"</code> <code>What</code> <code>&nbsp;is</code> <code>&nbsp;the</code> <code>&nbsp;sum</code> <code>&nbsp;of</code> <code>&nbsp;</code> <code>1</code> <code>2</code> <code>.</code> <code>3</code> <code>4</code> <code>5</code> <code>e</code> <code>+</code> <code>6</code> <code>&nbsp;and</code> <code>&nbsp;-</code> <code>2</code> <code>3</code> <code>.</code> <code>4</code> <code>5</code> <code>6</code> <code>e</code> <code>+</code> <code>7</code> <code>?</code> <code>","</code> <code>name</code> <code>":"</code> <code>fn</code> <code>_add</code> <code>_numbers</code> <code>","</code> <code>parameters</code> <code>":{"</code> <code>a</code> <code>":</code> <code>1</code> <code>2</code> <code>.</code> <code>3</code> <code>4</code> <code>5</code> <code>e</code> <code>+</code> <code>6</code> <code>,"</code> <code>b</code> <code>":-</code> <code>2</code> <code>3</code> <code>.</code> <code>4</code> <code>5</code> <code>6</code> <code>e</code> <code>+</code> <code>7</code> <code>}}</code>

<code>{"</code> <code>prompt</code> <code>":"</code> <code>Reverse</code> <code>&nbsp;the</code> <code>&nbsp;string</code> <code>&nbsp;\\"</code> <code>Hello</code> <code>\\\\</code> <code>t</code> <code>world</code> <code>\\\\</code> <code>n</code> <code>\\"</code> <code>","</code> <code>name</code> <code>":"</code> <code>fn</code> <code>_reverse</code> <code>_string</code> <code>","</code> <code>parameters</code> <code>":{"</code> <code>s</code> <code>":"</code> <code>Hello</code> <code>\\\\</code> <code>t</code> <code>world</code> <code>\\\\</code> <code>n</code> <code>"}}</code>

<code>{"</code> <code>prompt</code> <code>":"</code> <code>Reverse</code> <code>&nbsp;the</code> <code>&nbsp;string</code> <code>&nbsp;\\"</code> <code>It</code> <code>'s</code> <code>&nbsp;a</code> <code>&nbsp;beautiful</code> <code>&nbsp;day</code> <code>!</code> <code>","</code> <code>name</code> <code>":"</code> <code>fn</code> <code>_reverse</code> <code>_string</code> <code>","</code> <code>parameters</code> <code>":{"</code> <code>s</code> <code>":"</code> <code>It</code> <code>'s</code> <code>&nbsp;a</code> <code>&nbsp;beautiful</code> <code>&nbsp;day</code> <code>!"</code> <code>}}</code>

Note that opening and closing `"` for strings are packed together with the JSON grammar, like `","` and `":{"` (with an exception for `!"`). This informed the decision to generate the string values and the function names within the quotation marks.

Furthermore, note that the numbers are tokenized as single characters (with an exception for `:-`). This informed the decision to generate the numerical values character by character.

### Autofill and -complete

The greatest bottleneck for performance is getting the logits, so I try to reduce these computations in the algorithm. The JSON grammar, the keys, and the prompt are filled without computing logits.

That's also why the function names are autocompleted. To get the best result, the algorithm looks at the function names in their tokenized form, rather than strings.

### Feedback

While the program is running, the JSON object is also printed to the standard output, so you can see what's happening. Two different background colors are used, to indicate the separation between tokens.

With the `--verbose` flag, you can also see the tokens the LLM suggests and the algorithm chooses from. This was helpful in understanding the LLM.

## Performance

### Accuracy and Reliability

For the included input files, the algorithm runs correctly, as long as you include all functions you test for.

I noticed it sometimes struggles with leading zeros and exponents for numerical parameters.

The JSON format is always valid.

### Speed

The input files from the subject run in ca. 1&frac12; minutes on 42 cluster machines.

## Challenges

In some cases, older versions of my program made the LLM ramble. At first I only allowed a single `"` character to close a string, or a single `,` or `}` to close a number. It turned out the model wanted to produce something like `","` or `,"`, so it helped to be more permissive on the allowed tokens.

Another issue in the beginning of the project was figuring out how to set up the environment without flooding my home directory.

## Testing

### JSON Validity

You can test the validity of the JSONs the program produces with the `--test` flag. It will skip getting logits and take random tokens within the constraints that are set. The result will be nonsense, but one can check that this nonsense is valid JSON.

### Accuracy

To test the accuracy, I included two more function definition files which include more functions. These include functions with boolean arguments, functions with no arguments, and functions whose names are prefixes of each other (`fn_sort_words` and `fn_sort_words_reversed`).

A second prompts file is also included, with prompts containing, for example, leading zeros, an empty string, and special characters.

## Resources

* RFC 8259: STD 90: *The JavaScript Object Notation (JSON) Data Interchange Format*, https://www.rfc-editor.org/info/rfc8259/
* https://huggingface.co/Qwen/Qwen3-0.6B
* https://pydantic.dev/docs/validation/latest/get-started/

Claude was used for many tasks: setting up the working environment, helping with the LLM-SDK and with Pydantic, debugging, improving accuracy, and proofreading this document and the docstrings.
