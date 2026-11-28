# Ml-algo

## Code generation from JSON

`code_generator.generate_code_from_schema(path)` reads a JSON file and
concatenates the generated code blocks in the order listed in `components`.
Each component either specifies an imported module, a generator function in
that module, and optional `parameters` matching the function's arguments, or
provides a custom `code` string:

```json
{
  "components": [
    { "code": "custom_feature = X[:, 0]" }
  ]
}
```

Example schema (`model_schema.json`):

```json
{
  "components": [
    {
      "module": "data.generate",
      "function": "linear_data_generator",
      "parameters": {
        "n_samples": 100,
        "n_features": 2,
        "noise": 0.1,
        "random_state": 42
      }
    },
    {
      "module": "algorithms.regression",
      "function": "train_linear_model",
      "parameters": {
        "X_train": "X",
        "y_train": "y"
      }
    }
  ]
}
```

Generate and save the Python code:

```python
from pathlib import Path

from code_generator import generate_code_from_schema

code = generate_code_from_schema("model_schema.json")
Path("generated_model.py").write_text(code, encoding="utf-8")
```

Available module names are `algorithms.PCA`, `algorithms.classification`,
`algorithms.logistic_regression`, `algorithms.regression`,
`algorithms.unsupervised_alg`, `DL.NN`, `DL.transformer`, `data.generate`,
and `data.visulizer`. The selected module must contain the named generator
function. Parameters that represent Python expressions, such as `"X"` and
`"y"` above, are passed through to the generator as strings.

## Streamlit frontend

Install the frontend and generated-model dependency, then launch the app from
the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app provides a node canvas for data, model, and custom-code nodes. Connect
nodes to set code-generation order, select a node to edit its settings, and use
the Code editor tab to modify or download the resulting Python. The JSON schema
tab shows the matching pipeline definition. The app generates source code only;
it does not execute model training.
