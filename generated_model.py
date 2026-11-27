from sklearn import datasets

X, y = datasets.make_regression(
    n_samples=100,
    n_features=2,
    noise=0.1,
    random_state=42
)

from sklearn.linear_model import LinearRegression

model = LinearRegression()
model.fit(X, y)