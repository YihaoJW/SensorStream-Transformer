# Repository Guidelines

## Development

- Target **Python 3.10+** and keep code compatible with `uv`‑managed
  environments.
- Do not modify functionality in `src/`, focus on debugging and testing. And verify functionality via tests in `test/`.
- Use type hints and descriptive docstrings for public functions and classes.
- Prefer `rg` for code search instead of `grep`.
- Report any spotted inconsistencies from comment and code for human review and repair.

## Testing

- Prefer running tests via `uv run`; `uv` builds the package automatically for the run.
- If you are running outside `uv` (e.g., system Python), optionally install editable with `uv pip install -e .`.
- Use Python's built-in `unittest` for all test runs; the project is designed around `unittest`.
- Some tests require extra dependencies such as `torch`, `lightning` and `icecream`.

### Unittest layout

- Model-related tests: `test/model_related/`
    - Can run directly; no dataset or extra env required.
    - Examples:
        - `uv run -m unittest discover -s test/model_related -t . -v`
        - PyCharm (Path): set Target Path to `test/model_related`, Working dir to project root.

- Data-related tests: `test/data_related/`
    - Require environment variables that point to local dataset locations.
    - Provide these via a shell env file and source it before running tests.
    - Examples:
        - Prepare env files (examples in repo):
            - `test/envs` (e.g., `PAMAP_DATA_DIR=...`)
            - `test/testloc.env` (e.g., `ROOM_OCC_CSVS_DIR=...`)
        - Run with env loaded:
            - macOS/Linux:
              `set -a; source test/envs 2>/dev/null || true; source test/testloc.env 2>/dev/null || true; set +a; uv run -m unittest discover -s test/data_related -t . -v`
        - PyCharm: add the required variables in Run Configuration → Environment or check “Add content roots to
          PYTHONPATH” and load a `.env` via an EnvFile plugin.

Notes

- Top-level (`-t`) should be set to the project root when using `unittest discover` from IDEs to ensure imports resolve.
- To run the entire suite with `unittest` discovery (mind the env vars for data tests):
  `uv run -m unittest discover -s test -t . -v`.

## Documentation

- Keep examples in `external_scripts/` runnable and documented.

## Project Structure

- Core library code lives under `src/`.
- Training scripts reside in `external_scripts/` and regression tests in `test/`.
