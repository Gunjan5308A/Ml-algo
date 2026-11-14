from sklearn.linear_model import LinearRegression
import numpy as np




class linear_reg_with_gd:
    def __init__(self, X_train, y_train, lr, epochs):
        self.X_train = X_train
        self.y_train = y_train
        self.lr = lr
        self.epochs = epochs

        self.w = np.random.rand(len(self.X_train[0]), 1)
        self.b = np.random.rand(1)

        for i in range(self.epochs):
            y_pred = self.X_train @ self.w + self.b
            error = y_pred - self.y_train

        dw = (1 / len(self.X_train)) * (self.X_train.T @ error)
        db = (1 / len(self.X_train)) * np.sum(error)

        self.w -= self.lr * dw
        self.b -= self.lr * db

        print(f"Epoch {i+1}/{self.epochs}, Loss: {np.mean(error**2)}")

    def predict(self, X_test):
        return X_test @ self.w + self.b



def train_linear_model_with_gd(X_train, y_train, lr, epochs):

    model = linear_reg_with_gd(X_train, y_train, lr, epochs)
    return model




def train_linear_model(X_train, y_train):
    """
    Train a linear regression model.

    Args:
        X_train (array-like): Training data features.
        y_train (array-like): Training data target values.

    Returns:
        LinearRegression: An instance of the trained LinearRegression model.
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model    


    