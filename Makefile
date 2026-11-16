VENV		:=	$(or $(UV_PROJECT_ENVIRONMENT), .venv)

FUNC_DEF	?=	data/input/functions_definition.json
INPUT		?=	data/input/function_calling_tests.json
OUTPUT		?=	data/output/function_calls.json
VERBOSE		?=	0

install:
	uv sync

run:
	HF_HUB_OFFLINE=1 uv run -m src --verbose $(VERBOSE) \
		--functions_definition $(FUNC_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT) \

test:
	HF_HUB_OFFLINE=1 uv run -m src --test \
		--functions_definition $(FUNC_DEF) \
		--input $(INPUT) \
		--output $(OUTPUT) \

debug:
	uv run -m pdb -m src -f $(FUNC_DEF) -i $(INPUT) -o $(OUTPUT)

clean:
	rm -rf .mypy_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

fclean: clean
	uv cache clean
	rm -rf $(VENV) data/output
ifdef HF_HOME
	rm -rf "$(HF_HOME)/hub"
endif

lint:
	-uv run flake8 src
	uv run mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	-uv run flake8 src
	uv run mypy src --strict

.PHONY: install run test debug clean fclean lint lint-strict
