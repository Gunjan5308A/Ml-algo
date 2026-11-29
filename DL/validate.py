def validate_model(
    features="X_test",
    targets="y_test",
    model="model",
    criterion="criterion",
    target_dtype="float32",
):
    """Generate PyTorch evaluation code for held-out features and targets."""
    for name, value in (
        ("features", features),
        ("targets", targets),
        ("model", model),
        ("criterion", criterion),
    ):
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must be a non-empty Python expression.")
    if target_dtype not in {"float32", "long"}:
        raise ValueError("target_dtype must be either 'float32' or 'long'.")

    return f"""import torch

validation_features = torch.as_tensor({features.strip()}, dtype=torch.float32)
validation_targets = torch.as_tensor(
    {targets.strip()},
    dtype=torch.{target_dtype}
)

{model.strip()}.eval()
with torch.no_grad():
    validation_predictions = {model.strip()}(validation_features)
    validation_loss = {criterion.strip()}(
        validation_predictions.squeeze(),
        validation_targets.squeeze()
    )

print(f"Validation loss: {{validation_loss.item():.4f}}")
"""