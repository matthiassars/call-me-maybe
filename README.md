*This project has been created as part of the 42 curriculum by msars.*

# 🤙 Call Me Maybe

## Description

## Instructions

The packages are too big for the 42 home directories. To prevent flooding them, I set the UV and Hugging Face environment variables as follows:
```
export UV_CACHE_DIR=/goinfre/$USER/uv-cache
export UV_PROJECT_ENVIRONMENT=/goinfre/$USER/myproject-venv
export UV_LINK_MODE=hardlink

export HF_HOME=/sgoinfre/goinfre/Perso/$USER/hf
```
I've added this to my `.zshrc`.

To install the packages, run `uv sync` or `make install`.

Run the program with
```
uv run python -m src [--functions_definition <function definition file>] [--input <input file>] [--output <output file>]
```
The three flags are optional; the default file paths are:
* function definition file: `data/input/functions_definition.json`,
* input file: `data/input/function_calling_tests.json`,
* output file: `data/output/function_calls.json`.

You might get a warning saying; `Warning: You are sending unauthenticated requests to the HF Hub. Please set a HF_TOKEN to enable higher rate limits and faster downloads.` This can be silenced with
```  
export HF_HUB_OFFLINE=1
```

## Resources

* RFC 8259: STD 90: *The JavaScript Object Notation (JSON) Data Interchange Format*, https://www.rfc-editor.org/info/rfc8259/