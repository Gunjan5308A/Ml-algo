from skleanr.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import numpy as np


def train_logistic_model(X_train, y_train):
    """
    Train a logistic regression model.

    Args:
        X_train (array-like): Training data features.
        y_train (array-like): Training data target values.

    Returns:
        LogisticRegression: An instance of the trained LogisticRegression model.
    """
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    model = LogisticRegression()
    model.fit(X_scaled, y_train)
    return model

def train_logistic_model_with_backpropagation(X_train, y_train, lr, epochs):
    w = np.random.rand(len(X_train[0]), 1)
    b = np.random.rand(1)


    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    for i in range(epochs):
        z = X_scaled @ w + b
        y_pred = 1 / (1 + np.exp(-z))  # Sigmoid activation
        error = y_pred - y_train

        dw = (1 / len(X_train)) * (X_train.T @ error)
        db = (1 / len(X_train)) * np.sum(error)

        w -= lr * dw
        b -= lr * db

        print(f"Epoch {i+1}/{epochs}, Loss: {np.mean(error**2)}")

    return 

