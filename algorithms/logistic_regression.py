
#============================================== Sklearn Logistic Regression ==============================================

def train_logistic_model(X_train, y_train):
    code = f"""
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

class LogisticModel:
    def __init__(self):
        self.scaler = StandardScaler()
        self.model = LogisticRegression()

    def fit(self, X_train, y_train):
        X_scaled = self.scaler.fit_transform(X_train)
        self.model.fit(X_scaled, y_train)
        return self

    def predict(self, X_test):
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict(X_scaled)

    def predict_proba(self, X_test):
        X_scaled = self.scaler.transform(X_test)
        return self.model.predict_proba(X_scaled)


model = LogisticModel()
model.fit({X_train}, {y_train})
"""
    return code


#============================================== Logistic Regression with Backpropagation ==============================================

def train_logistic_model_with_backpropagation(
    X_train,
    y_train,
    lr=0.01,
    epochs=1000
):
    code = f"""
import numpy as np
from sklearn.preprocessing import StandardScaler

class LogisticRegressionGD:
    def __init__(self, lr={lr}, epochs={epochs}):
        self.lr = lr
        self.epochs = epochs
        self.w = None
        self.b = None
        self.scaler = StandardScaler()

    def sigmoid(self, z):
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))

    def fit(self, X_train, y_train):
        X_train = np.asarray(X_train)
        y_train = np.asarray(y_train).reshape(-1, 1)

        X_scaled = self.scaler.fit_transform(X_train)

        n_samples, n_features = X_scaled.shape

        self.w = np.zeros((n_features, 1))
        self.b = 0.0

        for i in range(self.epochs):
            z = X_scaled @ self.w + self.b
            y_pred = self.sigmoid(z)

            error = y_pred - y_train

            dw = (1 / n_samples) * (X_scaled.T @ error)
            db = (1 / n_samples) * np.sum(error)

            self.w -= self.lr * dw
            self.b -= self.lr * db

            if (i + 1) % 100 == 0:
                epsilon = 1e-15
                loss = -np.mean(
                    y_train * np.log(y_pred + epsilon) +
                    (1 - y_train) * np.log(1 - y_pred + epsilon)
                )
                print(f"Epoch {{i+1}}/{{self.epochs}}, Loss: {{loss}}")

        return self

    def predict_proba(self, X_test):
        X_scaled = self.scaler.transform(X_test)
        return self.sigmoid(X_scaled @ self.w + self.b)

    def predict(self, X_test, threshold=0.5):
        probabilities = self.predict_proba(X_test)
        return (probabilities >= threshold).astype(int)


model = LogisticRegressionGD()
model.fit({X_train}, {y_train})
"""
    return code
