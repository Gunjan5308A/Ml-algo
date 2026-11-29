def generate_predictions(
    features="X_test",
    model="model",
    result_name="predictions",
):
    """Generate PyTorch inference code and store results as a NumPy array."""
    for name, value in (("features", features), ("model", model)):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty Python expression.")
    if not isinstance(result_name, str) or not result_name.isidentifier():
        raise ValueError("result_name must be a valid Python identifier.")

    return f"""import torch

prediction_features = torch.as_tensor(
    {features.strip()},
    dtype=torch.float32
)

{model.strip()}.eval()
with torch.no_grad():
    prediction_output = {model.strip()}(prediction_features)
    {result_name} = prediction_output.detach().cpu().numpy()

print({result_name})
"""