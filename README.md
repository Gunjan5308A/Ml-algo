# Ml-algo

## Code generation from JSON

`code_generator.generate_code_from_schema(path)` reads a JSON file, moves
top-level imports from valid generated components into a shared header, and
keeps component code in schema order with blank lines between blocks. Each
component either specifies an imported module, a generator function in that
module, and optional `parameters` matching the function's arguments, or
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
`algorithms.unsupervised_alg`, `DL.NN`, `DL.CustomNN`, `DL.train`,
`DL.validate`, `DL.predict`, `DL.transformer`, `data.generate`,
`data.data_loader`, and `data.visulizer`. The selected module must contain the
named generator function. Parameters that represent Python expressions, such
as `"X"` and `"y"` above, are passed through to the generator as strings.

## Streamlit frontend

Install the frontend and generated-model dependency, then launch the app from
the repository root:

```bash
python -m pip install -r requirements.txt
streamlit run streamlit_app.py
```

The app groups its canvas palette into data/custom-code, ML, and DL nodes.
Connect nodes to set code-generation order, select a node to edit its settings,
and use the Code editor tab to modify or download the resulting Python. DL model
nodes have a separate settings panel for input/output sizes and each hidden
layer's width and activation. The custom neural network editor accepts layer
names and optional input/output expressions, and the data loader supports CSV
and JSON files. Data nodes can be followed by a configurable train/test split.
DL nodes include full-batch, mini-batch, and stochastic training, loss and
optimizer setup, held-out validation, and prediction. The JSON schema tab shows
the matching pipeline definition. The app generates source code only; it does
not execute model training.

### Adding workflow components

Workflow choices live in [`workflow_components.py`](./workflow_components.py).
To add another data or ML model choice, add its display name and
`(module, function)` pair to the relevant registry. The function must return a
Python source string and its module must be available in the code generator's
`_COMPONENT_MODULES` allowlist in [`code_generator.py`](./code_generator.py).
If a new ML model needs parameters not already covered by
`_edit_model_parameters` in `streamlit_app.py`, add its controls there as well.

To add a DL architecture, add a descriptor to `DL_MODEL_COMPONENTS` with its
module, function, default parameters, and settings-editor name. The existing
`feedforward` editor supports `input_features`, `output_features`, and a
`hidden_layers` list containing `units` and `activation`. For a different
parameter shape, add a corresponding editor in `streamlit_app.py` and use its
name in the descriptor. This keeps the palette and model configuration separate
from the canvas and code-generation flow.
