VENV := $(or $(UV_PROJECT_ENVIRONMENT),.venv)

install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
	rm -rf $(VENV) .mypy_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

fclean: clean
	rm -rf data/output
	uv cache clean
ifdef HF_HOME
	rm -rf "$(HF_HOME)/hub"
endif

lint:
	flake8 src
	mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	flake8 src
	mypy src --strict

.PHONY: install run debug clean fclean lint lint-strict
