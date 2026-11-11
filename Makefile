VENV := $(or $(UV_PROJECT_ENVIRONMENT),.venv)

install:
	uv sync

run:
	HF_HUB_OFFLINE=1 uv run -m src

debug:
	uv run -m pdb -m src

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

.PHONY: install run debug clean fclean lint lint-strict
