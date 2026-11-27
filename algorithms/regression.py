
#============================================== Linear Regression with Gradient Descent ==============================================

def train_linear_model_with_gd(
    X_train,
    y_train,
    lr=0.01,
    epochs=1000
):
    code = f"""
import numpy as np

class LinearRegressionGD:
    def __init__(self, lr={lr}, epochs={epochs}):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1, 1)

        n_samples, n_features = X_train.shape

        self.w = np.random.rand(n_features, 1)
        self.b = np.zeros((1,))

        for i in range(self.epochs):
            y_pred = X_train @ self.w + self.b
            error = y_pred - y_train

            dw = (2 / n_samples) * (X_train.T @ error)
            db = (2 / n_samples) * np.sum(error)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            if (i + 1) % 100 == 0:
                loss = np.mean(error ** 2)
                print(f"Epoch {{i+1}}/{{self.epochs}}, Loss: {{loss}}")

        return self

    def predict(self, X_test):
        X_test = np.asarray(X_test)
        return X_test @ self.w + self.b


model = LinearRegressionGD()
model.fit({X_train}, {y_train})
"""
    return code


#============================================== Sklearn Linear Regression ==============================================

def train_linear_model(X_train, y_train):

    code = f"""
from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit({X_train}, {y_train})
"""
    return code
