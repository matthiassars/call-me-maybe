install:
	uv sync

run:
	uv run python -m src

debug:
	uv run python -m pdb -m src

clean:
s	rm -rf .venv .mypy_cache
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +
	@test -n "$(UV_PROJECT_ENVIRONMENT)" || { echo "UV_PROJECT_ENVIRONMENT is not set, refusing to delete"; exit 1; }
	rm -rf "$(UV_PROJECT_ENVIRONMENT)"

fclean: clean
	rm -rf data/output
	uv cache clean
	@test -n "$(HF_HOME)" || { echo "HF_HOME is not set, refusing to delete"; exit 1; }
	@case "$(HF_HOME)" in */hf) ;; *) echo "HF_HOME does not end in /hf, refusing to delete"; exit 1;; esac
	rm -rf "$(HF_HOME)"

lint:
	flake8 src
	mypy src --warn-return-any --warn-unused-ignores --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs

lint-strict:
	flake8 src
	mypy src --strict

.PHONY: install run debug clean fclean lint lint-strict
