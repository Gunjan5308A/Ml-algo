DATA_COMPONENTS = {
    "Linear regression": ("data.generate", "linear_data_generator"),
    "Classification": ("data.generate", "classification_data_generator"),
    "Clustering blobs": ("data.generate", "clustering_data_generator"),
    "Two moons": ("data.generate", "generate_non_linear_data"),
    "Load tabular data": ("data.data_loader", "load_data"),
}

DATA_SPLIT_COMPONENT = {
    "module": "data.data_loader",
    "function": "train_test_split",
    "defaults": {"test_size": 0.2, "random_state": 42, "shuffle": True},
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
    },
    "Custom neural network": {
        "module": "DL.CustomNN",
        "function": "generate_custom_nn",
        "editor": "custom_nn",
        "docs_url": "",
        "defaults": {
            "layers": [
                {
                    "layer_name": "nn.Linear",
                    "input": "input_features",
                    "output": "output_features",
                }
            ],
        },
    },
}

DL_TRAINING_COMPONENTS = {
    "Full batch": {
        "module": "DL.train",
        "function": "full_batch",
        "defaults": {"epochs": 100},
    },
    "Mini-batch": {
        "module": "DL.train",
        "function": "train_MiniBatch",
        "defaults": {"epochs": 100, "batch_size": 32},
    },
    "Stochastic": {
        "module": "DL.train",
        "function": "train_SGD",
        "defaults": {"epochs": 100},
    },
}

DL_LOSS_COMPONENT = {
    "module": "DL.CustomNN",
    "function": "loss_function",
    "options": [
        "MSELoss",
        "L1Loss",
        "SmoothL1Loss",
        "CrossEntropyLoss",
        "BCELoss",
        "BCEWithLogitsLoss",
    ],
    "defaults": {"loss_function": "MSELoss"},
}

DL_OPTIMIZER_COMPONENT = {
    "module": "DL.CustomNN",
    "function": "optimizer_function",
    "options": ["Adam", "AdamW", "SGD", "RMSprop", "Adagrad"],
    "defaults": {"optimizer_function": "Adam", "learning_rate": 0.001},
}

DL_VALIDATION_COMPONENT = {
    "module": "DL.validate",
    "function": "validate_model",
    "defaults": {
        "features": "X_test",
        "targets": "y_test",
        "model": "model",
        "criterion": "criterion",
        "target_dtype": "float32",
    },
}

DL_PREDICTION_COMPONENT = {
    "module": "DL.predict",
    "function": "generate_predictions",
    "defaults": {
        "features": "X_test",
        "model": "model",
        "result_name": "predictions",
    },
}
