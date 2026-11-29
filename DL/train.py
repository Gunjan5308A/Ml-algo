def full_batch(epochs):

    model = f"""
import torch

# Convert data into tensors
X_tensor = torch.tensor(
    X,
    dtype=torch.float32
)

y_tensor = torch.tensor(
    y,
    dtype=torch.float32
)

# Training configuration
epochs = {epochs}

# Training loop
for epoch in range(epochs):

    model.train()

    predictions = model(X_tensor)

    loss = criterion(
        predictions.squeeze(),
        y_tensor
    )

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {{epoch+1}}, "
            f"Loss: {{loss.item():.4f}}"
        )
"""
    return model





def train_MiniBatch(epochs, batch_size):

    model = f"""
import torch

# Convert data into tensors
X_tensor = torch.tensor(
    X,
    dtype=torch.float32
)

y_tensor = torch.tensor(
    y,
    dtype=torch.float32
)

# Training configuration
epochs = {epochs}
batch_size = {batch_size}

# Training loop
for epoch in range(epochs):

    model.train()

    # Shuffle data
    indices = torch.randperm(X_tensor.shape[0])

    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]

    epoch_loss = 0.0

    for i in range(0, X_tensor.shape[0], batch_size):

        X_batch = X_shuffled[i:i + batch_size]
        y_batch = y_shuffled[i:i + batch_size]

        predictions = model(X_batch)

        loss = criterion(
            predictions.squeeze(),
            y_batch
        )

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item() * X_batch.shape[0]

    epoch_loss /= X_tensor.shape[0]

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {{epoch+1}}, "
            f"Loss: {{epoch_loss:.4f}}"
        )
"""
    return model


def train_SGD(epochs):

    model = f"""
import torch

# Convert data into tensors
X_tensor = torch.tensor(
    X,
    dtype=torch.float32
)

y_tensor = torch.tensor(
    y,
    dtype=torch.float32
)

# Training configuration
epochs = {epochs}

# Training loop
for epoch in range(epochs):

    model.train()

    # Shuffle samples
    indices = torch.randperm(X_tensor.shape[0])

    X_shuffled = X_tensor[indices]
    y_shuffled = y_tensor[indices]

    epoch_loss = 0.0

    for i in range(X_tensor.shape[0]):

        # Select one sample
        X_sample = X_shuffled[i].unsqueeze(0)
        y_sample = y_shuffled[i].unsqueeze(0)

        # Forward pass
        predictions = model(X_sample)

        loss = criterion(
            predictions.squeeze(),
            y_sample.squeeze()
        )

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    epoch_loss /= X_tensor.shape[0]

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {{epoch+1}}, "
            f"Loss: {{epoch_loss:.4f}}"
        )
"""

    return model
