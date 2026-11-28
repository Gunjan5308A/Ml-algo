## Commands

- Run focused tests from the repository root with `python -m unittest discover -s tests -v`.
- Run the code-generation example from the repository root with `python test.py`. It reads `model_schema.json` and overwrites `generated_model.py`; this is an example runner, not part of the test suite.
- Check Python syntax with `python -m py_compile code_generator.py` or `python -m py_compile generated_model.py`.
- No build or lint configuration is currently present.

## Architecture

- `code_generator.py` is the orchestration layer. It loads a JSON object with a `components` array, resolves each component's module and function through `_COMPONENT_MODULES`, calls the function with `parameters`, and joins the returned code strings in array order.
- Functions in `algorithms/`, `data/`, and `DL/` are primarily code templates: they return Python source as strings. Calling them assembles generated source; it does not itself fit or execute the generated model.
- `model_schema.json` is the example component pipeline; `test.py` runs it and writes `generated_model.py`. Generated snippets may depend on variables emitted by earlier components, such as `X` and `y`.
- Run scripts from the repository root. The code imports `algorithms`, `data`, and `DL` as namespace packages, and `test.py` resolves its schema and output paths relative to the current directory.

## Repository conventions

- Schema component module names must match the keys in `_COMPONENT_MODULES` exactly. When exposing a new template module to schemas, update its import and allowlist entry in `code_generator.py`.
- `function` must name a callable code-template function in the selected module. `parameters` is optional and is passed as keyword arguments to that function.
- Template parameters that represent source expressions are passed as strings (for example, `"X"` generates a reference to `X`); template functions control how literal values are represented. Preserve component ordering when generated blocks consume earlier blocks' variables.
- Keep schema module paths and imports consistent with the existing case-sensitive filenames and spellings, including `algorithms.PCA`, `algorithms.unsupervised_alg`, and `data.visulizer`.
- Streamlit palette choices and defaults live in `workflow_components.py`; module imports used by schemas must also appear in `code_generator.py`'s `_COMPONENT_MODULES` allowlist.
