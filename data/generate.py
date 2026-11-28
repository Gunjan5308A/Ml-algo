
#============================================== Linear Data Generator ==============================================

def linear_data_generator(
    n_samples=100,
    n_features=1,
    noise=0.1,
    random_state=None
):
    code = f"""
from sklearn import datasets

X, y = datasets.make_regression(
    n_samples={n_samples},
    n_features={n_features},
    noise={noise},
    random_state={random_state!r}
)
"""
    return code


#============================================== Classification Data Generator ==============================================

def classification_data_generator(
    n_samples=100,
    n_features=2,
    n_classes=2,
    random_state=None
):
    code = f"""
from sklearn import datasets

X, y = datasets.make_classification(
    n_samples={n_samples},
    n_features={n_features},
    n_informative=max(2, {n_classes}),
    n_redundant=0,
    n_classes={n_classes},
    random_state={random_state!r}
)
"""
    return code


#============================================== Clustering Data Generator ==============================================

def clustering_data_generator(
    n_samples=100,
    n_features=2,
    n_clusters=3,
    random_state=None
):
    code = f"""
from sklearn import datasets

X, y = datasets.make_blobs(
    n_samples={n_samples},
    n_features={n_features},
    centers={n_clusters},
    random_state={random_state!r}
)
"""
    return code


#============================================== Non Linear Data Generator ==============================================

def generate_non_linear_data(
    n_samples=100,
    n_features=2,
    noise=0.1,
    random_state=None
):
    if n_features != 2:
        raise ValueError("make_moons generates exactly 2 features.")

    code = f"""
from sklearn import datasets
import numpy as np

X, y = datasets.make_moons(
    n_samples={n_samples},
    noise={noise},
    random_state={random_state!r}
)

y = y.reshape(-1, 1)
"""
    return code
