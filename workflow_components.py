DATA_COMPONENTS = {
    "Linear regression": ("data.generate", "linear_data_generator"),
    "Classification": ("data.generate", "classification_data_generator"),
    "Clustering blobs": ("data.generate", "clustering_data_generator"),
    "Two moons": ("data.generate", "generate_non_linear_data"),
}

ML_MODEL_COMPONENTS = {
    "Regression": {
        "Linear regression (scikit-learn)": (
            "algorithms.regression",
            "train_linear_model",
        ),
        "Linear regression (gradient descent)": (
            "algorithms.regression",
            "train_linear_model_with_gd",
        ),
    },
    "Classification": {
        "K-nearest neighbors": ("algorithms.classification", "train_knn"),
        "Decision tree": ("algorithms.classification", "train_decision_tree"),
        "Random forest": ("algorithms.classification", "train_random_forest"),
        "Gradient boosting": ("algorithms.classification", "train_gradient_boosting"),
        "Support vector machine": ("algorithms.classification", "train_svm"),
        "Logistic regression": (
            "algorithms.logistic_regression",
            "train_logistic_model",
        ),
        "Logistic regression (gradient descent)": (
            "algorithms.logistic_regression",
            "train_logistic_model_with_backpropagation",
        ),
    },
    "Clustering": {
        "K-means": ("algorithms.unsupervised_alg", "train_kmeans"),
        "DBSCAN": ("algorithms.unsupervised_alg", "train_dbscan"),
    },
}

DL_MODEL_COMPONENTS = {
    "Feed-forward network (PyTorch)": {
        "module": "DL.NN",
        "function": "generate_feedforward_model",
        "editor": "feedforward",
        "defaults": {
            "input_features": 2,
            "output_features": 1,
            "hidden_layers": [
                {"units": 16, "activation": "ReLU"},
                {"units": 8, "activation": "ReLU"},
            ],
        },
    }
}
