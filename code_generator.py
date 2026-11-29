import json
from pathlib import Path

from algorithms import PCA, classification, logistic_regression, regression, unsupervised_alg
from DL import (
    CustomNN,
    NN,
    predict as dl_predict,
    train as dl_train,
    transformer,
    validate as dl_validate,
)
from data import data_loader, generate, visulizer


_COMPONENT_MODULES = {
    "algorithms.PCA": PCA,
    "algorithms.classification": classification,
    "algorithms.logistic_regression": logistic_regression,
    "algorithms.regression": regression,
    "algorithms.unsupervised_alg": unsupervised_alg,
    "DL.NN": NN,
    "DL.CustomNN": CustomNN,
    "DL.train": dl_train,
    "DL.validate": dl_validate,
    "DL.predict": dl_predict,
    "DL.transformer": transformer,
    "data.generate": generate,
    "data.data_loader": data_loader,
    "data.visulizer": visulizer,
}


def generate_code_from_schema(schema_path: str | Path) -> str:
    """Generate code by calling components declared in a JSON schema.

    The schema must contain a ``components`` array. Entries either name an
    imported module and code-generating function, with optional parameters, or
    provide a raw ``code`` string:

    ``{"module": "data.generate", "function": "linear_data_generator",
    "parameters": {"n_samples": 100}}``
    """
    with Path(schema_path).open(encoding="utf-8") as schema_file:
        schema = json.load(schema_file)

    return generate_code(schema)


def generate_code(schema: object) -> str:
    """Generate code from an already-loaded schema object."""
    if not isinstance(schema, dict) or not isinstance(schema.get("components"), list):
        raise ValueError("The JSON schema must contain a 'components' array.")

    code_blocks = []
    for index, component in enumerate(schema["components"]):
        if not isinstance(component, dict):
            raise ValueError(f"Component {index} must be a JSON object.")

        if "code" in component:
            code = component["code"]
            if not isinstance(code, str):
                raise TypeError(f"Component {index} 'code' must be a string.")
            if code.strip():
                code_blocks.append(code.strip())
            continue

        module_name = component.get("module")
        function_name = component.get("function")
        parameters = component.get("parameters", {})

        if not isinstance(module_name, str) or not isinstance(function_name, str):
            raise ValueError(
                f"Component {index} must specify string 'module' and 'function' fields."
            )
        if not isinstance(parameters, dict):
            raise ValueError(f"Component {index} 'parameters' must be a JSON object.")

        module = _COMPONENT_MODULES.get(module_name)
        if module is None:
            raise ValueError(f"Component {index} uses unsupported module {module_name!r}.")

        code_generator = getattr(module, function_name, None)
        if not callable(code_generator):
            raise ValueError(
                f"Component {index} uses unknown function "
                f"{function_name!r} in module {module_name!r}."
            )

        code = code_generator(**parameters)
        if not isinstance(code, str):
            raise TypeError(
                f"Component {index} ({module_name}.{function_name}) "
                "did not return a code string."
            )
        if code.strip():
            code_blocks.append(code.strip())

    return "\n\n".join(code_blocks)
