def build_feedforward_model(component_layers):
    model_layer = ""
    for i in component_layers:
        model_layer += str(i) + ","
    model = f'import torch\nimport torch.nn as nn\nmodel = nn.Sequential({model_layer})'
    return model

def loss_function(loss_function):
    allowed_losses = {
        "MSELoss",
        "L1Loss",
        "SmoothL1Loss",
        "CrossEntropyLoss",
        "BCELoss",
        "BCEWithLogitsLoss",
    }
    if loss_function not in allowed_losses:
        raise ValueError(f"Unsupported loss function: {loss_function!r}.")
    return f"import torch.nn as nn\n\ncriterion = nn.{loss_function}()"

def optimizer_function(optimizer_function, learning_rate):
    import math

    allowed_optimizers = {"Adam", "AdamW", "SGD", "RMSprop", "Adagrad"}
    if optimizer_function not in allowed_optimizers:
        raise ValueError(f"Unsupported optimizer: {optimizer_function!r}.")
    if (
        isinstance(learning_rate, bool)
        or not isinstance(learning_rate, (int, float))
        or not math.isfinite(learning_rate)
        or learning_rate <= 0
    ):
        raise ValueError("learning_rate must be a positive finite number.")
    return (
        "import torch\n\n"
        f"optimizer = torch.optim.{optimizer_function}("
        f"model.parameters(), lr={learning_rate!r})"
    )


def generate_custom_nn(layers):
    """Generate a PyTorch Sequential model from user-provided layer expressions."""
    if not isinstance(layers, list):
        raise TypeError("layers must be a list of layer objects.")

    layer_calls = []
    for index, layer in enumerate(layers):
        if not isinstance(layer, dict):
            raise TypeError(f"Layer {index + 1} must be an object.")

        layer_name = layer.get("layer_name")
        if not isinstance(layer_name, str) or not layer_name.strip():
            raise ValueError(f"Layer {index + 1} needs a layer name.")

        input_value = layer.get("input")
        output_value = layer.get("output")
        if input_value is not None and not isinstance(input_value, str):
            raise TypeError(f"Layer {index + 1} input must be text or None.")
        if output_value is not None and not isinstance(output_value, str):
            raise TypeError(f"Layer {index + 1} output must be text or None.")

        arguments = []
        if input_value is not None and input_value.strip().casefold() != "none":
            arguments.append(input_value.strip())
            if output_value is not None and output_value.strip().casefold() != "none":
                arguments.append(output_value.strip())

        layer_calls.append(f"{layer_name.strip()}({', '.join(arguments)})")

    layers_code = "\n".join(f"    {layer_call}," for layer_call in layer_calls)
    return (
        "import torch.nn as nn\n\n"
        "model = nn.Sequential(\n"
        f"{layers_code}\n"
        ")"
    )
