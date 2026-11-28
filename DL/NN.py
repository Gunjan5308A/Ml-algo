def quick_NN(components, input_shape, output_shape):
    model_layer = ""
    for i in range(len(components)):
        model_layer += "nn." + str(i) + ", "

    model = "import torch.nn as nn \nmodel = nn.Sequential({model_layer})"
    return model


def generate_feedforward_model(
    input_features: int = 2,
    output_features: int = 1,
    hidden_layers: list[dict[str, object]] | None = None,
) -> str:
    """Generate a configurable PyTorch feed-forward model class."""
    for name, value in (
        ("input_features", input_features),
        ("output_features", output_features),
    ):
        if type(value) is not int or value < 1:
            raise ValueError(f"{name} must be a positive integer.")

    if hidden_layers is None:
        hidden_layers = []
    if not isinstance(hidden_layers, list):
        raise TypeError("hidden_layers must be a list of layer objects.")

    allowed_activations = {"ReLU", "Tanh", "Sigmoid", "GELU"}
    layer_lines = []
    previous_features = input_features
    for index, layer in enumerate(hidden_layers):
        if not isinstance(layer, dict):
            raise TypeError(f"Hidden layer {index + 1} must be an object.")
        units = layer.get("units")
        activation = layer.get("activation")
        if type(units) is not int or units < 1:
            raise ValueError(
                f"Hidden layer {index + 1} units must be a positive integer."
            )
        if not isinstance(activation, str) or activation not in allowed_activations:
            raise ValueError(
                f"Hidden layer {index + 1} activation must be one of "
                f"{', '.join(sorted(allowed_activations))}."
            )
        layer_lines.extend(
            [
                f"nn.Linear({previous_features}, {units}),",
                f"nn.{activation}(),",
            ]
        )
        previous_features = units

    layer_lines.append(f"nn.Linear({previous_features}, {output_features}),")
    layers = "\n".join(f"            {line}" for line in layer_lines)
    return (
        "from torch import nn\n\n"
        "class GeneratedModel(nn.Module):\n"
        "    def __init__(self):\n"
        "        super().__init__()\n"
        "        self.layers = nn.Sequential(\n"
        f"{layers}\n"
        "        )\n\n"
        "    def forward(self, features):\n"
        "        return self.layers(features)\n\n"
        "model = GeneratedModel()"
    )

