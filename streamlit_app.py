import json
from copy import deepcopy
from uuid import uuid4

import streamlit as st
from streamlit_flow import streamlit_flow
from streamlit_flow.elements import StreamlitFlowEdge, StreamlitFlowNode
from streamlit_flow.state import StreamlitFlowState

from code_generator import generate_code
from workflow_components import (
    DATA_COMPONENTS,
    DATA_SPLIT_COMPONENT,
    DL_LOSS_COMPONENT,
    DL_MODEL_COMPONENTS,
    DL_OPTIMIZER_COMPONENT,
    DL_PREDICTION_COMPONENT,
    DL_TRAINING_COMPONENTS,
    DL_VALIDATION_COMPONENT,
    ML_MODEL_COMPONENTS,
)


def _node_content(config: dict) -> str:
    if config["kind"] == "data":
        return f"### DATA\n{config['dataset']}"
    if config["kind"] == "split":
        return "### DATA SPLIT\nTrain/test split"
    if config["kind"] == "model":
        if config.get("family", "ML") == "DL":
            return f"### DEEP LEARNING MODEL\n{config['algorithm']}"
        return f"### {config['task'].upper()} MODEL\n{config['algorithm']}"
    if config["kind"] == "training":
        return f"### DL TRAINING\n{config['algorithm']}"
    if config["kind"] == "loss":
        return f"### LOSS FUNCTION\n{config['parameters']['loss_function']}"
    if config["kind"] == "optimizer":
        return f"### OPTIMIZER\n{config['parameters']['optimizer_function']}"
    if config["kind"] == "validation":
        return "### VALIDATION\nEvaluate model"
    if config["kind"] == "prediction":
        return "### PREDICTION\nGenerate predictions"
    return "### CUSTOM CODE\nEditable Python node"


def _node_label(config: dict) -> str:
    if config["kind"] == "data":
        return f"Data · {config['dataset']}"
    if config["kind"] == "split":
        return "Train/test split"
    if config["kind"] == "model":
        if config.get("family", "ML") == "DL":
            return f"DL model · {config['algorithm']}"
        return f"{config['task']} model · {config['algorithm']}"
    if config["kind"] == "training":
        return f"DL training · {config['algorithm']}"
    if config["kind"] == "loss":
        return f"DL loss · {config['parameters']['loss_function']}"
    if config["kind"] == "optimizer":
        return f"Optimizer · {config['parameters']['optimizer_function']}"
    if config["kind"] == "validation":
        return "Model validation"
    if config["kind"] == "prediction":
        return "Model prediction"
    return "Custom code node"


def _create_node(
    node_id: str,
    config: dict,
    position: tuple[int, int],
    selected: bool = False,
) -> StreamlitFlowNode:
    kind = config["kind"]
    colors = {
        "data": ("#dbeafe", "#1d4ed8"),
        "split": ("#ccfbf1", "#0f766e"),
        "model": ("#ede9fe", "#6d28d9"),
        "training": ("#dcfce7", "#15803d"),
        "loss": ("#ffedd5", "#c2410c"),
        "optimizer": ("#fce7f3", "#be185d"),
        "validation": ("#e0e7ff", "#4338ca"),
        "prediction": ("#f3e8ff", "#7e22ce"),
        "custom": ("#fef3c7", "#b45309"),
    }
    background, border = colors[kind]
    return StreamlitFlowNode(
        node_id,
        position,
        {"content": _node_content(config)},
        "input" if kind == "data" else "default",
        "right",
        "left",
        selected=selected,
        connectable=True,
        selectable=True,
        deletable=True,
        style={
            "width": "220px",
            "padding": "10px",
            "borderRadius": "12px",
            "border": f"1px solid {border}",
            "background": background,
            "color": "#172033",
        },
    )


def _initial_workflow() -> tuple[StreamlitFlowState, dict]:
    data_config = {
        "kind": "data",
        "dataset": "Linear regression",
        "parameters": {
            "n_samples": 500,
            "n_features": 2,
            "noise": 0.1,
            "random_state": 42,
        },
    }
    model_config = {
        "kind": "model",
        "family": "ML",
        "task": "Regression",
        "algorithm": "Linear regression (scikit-learn)",
        "parameters": {"X_train": "X", "y_train": "y"},
    }
    configs = {"data-1": data_config, "model-1": model_config}
    nodes = [
        _create_node("data-1", data_config, (80, 140)),
        _create_node("model-1", model_config, (420, 140)),
    ]
    edges = [
        StreamlitFlowEdge(
            "data-to-model",
            "data-1",
            "model-1",
            marker_end={"type": "arrowclosed"},
            deletable=True,
        )
    ]
    return StreamlitFlowState(nodes, edges), configs


def _initialize_session() -> None:
    if "workflow_state" not in st.session_state:
        workflow_state, configs = _initial_workflow()
        st.session_state.workflow_state = workflow_state
        st.session_state.node_configs = configs
        st.session_state.active_node_id = "data-1"
        st.session_state.fit_workflow = True
    if "last_flow_selection" not in st.session_state:
        st.session_state.last_flow_selection = (
            st.session_state.workflow_state.selected_id
        )
    if "fit_workflow" not in st.session_state:
        st.session_state.fit_workflow = True
    if "generated_code" not in st.session_state:
        st.session_state.generated_code = ""
    if "code_editor" not in st.session_state:
        st.session_state.code_editor = ""
    if "generated_schema" not in st.session_state:
        st.session_state.generated_schema = None


def _touch_workflow_state(state: StreamlitFlowState) -> None:
    state.timestamp += 1


def _add_node(
    kind: str,
    family: str = "ML",
    dataset: str | None = None,
) -> None:
    state = st.session_state.workflow_state
    configs = st.session_state.node_configs
    node_id = f"{kind}-{uuid4().hex[:8]}"
    x_position = max(
        (node.position["x"] for node in state.nodes),
        default=80,
    ) + 300

    if kind == "data":
        selected_dataset = dataset or "Linear regression"
        parameters = (
            {"data_type": "csv", "file_path": "data.csv", "target": None}
            if selected_dataset == "Load tabular data"
            else {
                "n_samples": 500,
                "n_features": 2,
                "noise": 0.1,
                "random_state": 42,
            }
        )
        config = {
            "kind": "data",
            "dataset": selected_dataset,
            "parameters": parameters,
        }
    elif kind == "model" and family == "DL":
        algorithm = next(iter(DL_MODEL_COMPONENTS))
        config = {
            "kind": "model",
            "family": "DL",
            "algorithm": algorithm,
            "parameters": deepcopy(DL_MODEL_COMPONENTS[algorithm]["defaults"]),
        }
    elif kind == "model":
        task = "Regression"
        algorithm = next(iter(ML_MODEL_COMPONENTS[task]))
        config = {
            "kind": "model",
            "family": "ML",
            "task": task,
            "algorithm": algorithm,
            "parameters": {"X_train": "X", "y_train": "y"},
        }
    elif kind == "split":
        config = {
            "kind": "split",
            "parameters": deepcopy(DATA_SPLIT_COMPONENT["defaults"]),
        }
    elif kind == "training":
        algorithm = next(iter(DL_TRAINING_COMPONENTS))
        config = {
            "kind": "training",
            "algorithm": algorithm,
            "parameters": deepcopy(DL_TRAINING_COMPONENTS[algorithm]["defaults"]),
        }
    elif kind in {"loss", "optimizer", "validation", "prediction"}:
        component = {
            "loss": DL_LOSS_COMPONENT,
            "optimizer": DL_OPTIMIZER_COMPONENT,
            "validation": DL_VALIDATION_COMPONENT,
            "prediction": DL_PREDICTION_COMPONENT,
        }[kind]
        config = {
            "kind": kind,
            "parameters": deepcopy(component["defaults"]),
        }
    else:
        config = {
            "kind": "custom",
            "code": "# Custom code node\n# Add Python statements here.\n",
        }

    state.nodes.append(_create_node(node_id, config, (x_position, 140), selected=True))
    if kind == "split":
        existing_data_nodes = [
            node
            for node in state.nodes[:-1]
            if configs.get(node.id, {}).get("kind") == "data"
        ]
        if existing_data_nodes:
            data_node_id = existing_data_nodes[0].id
            old_targets = [
                edge.target for edge in state.edges if edge.source == data_node_id
            ]
            state.edges = [
                edge for edge in state.edges if edge.source != data_node_id
            ]
            state.edges.append(
                StreamlitFlowEdge(
                    f"edge-{uuid4().hex[:8]}",
                    data_node_id,
                    node_id,
                    marker_end={"type": "arrowclosed"},
                    deletable=True,
                )
            )
            for target_id in old_targets:
                state.edges.append(
                    StreamlitFlowEdge(
                        f"edge-{uuid4().hex[:8]}",
                        node_id,
                        target_id,
                        marker_end={"type": "arrowclosed"},
                        deletable=True,
                    )
                )
        elif len(state.nodes) > 1:
            state.edges.append(
                StreamlitFlowEdge(
                    f"edge-{uuid4().hex[:8]}",
                    state.nodes[-2].id,
                    node_id,
                    marker_end={"type": "arrowclosed"},
                    deletable=True,
                )
            )
    elif kind != "data" and len(state.nodes) > 1:
        source_id = state.nodes[-2].id
        state.edges.append(
            StreamlitFlowEdge(
                f"edge-{uuid4().hex[:8]}",
                source_id,
                node_id,
                marker_end={"type": "arrowclosed"},
                deletable=True,
            )
        )
    state.selected_id = node_id
    configs[node_id] = config
    _touch_workflow_state(state)
    st.session_state.active_node_id = node_id
    st.session_state["active-node-selector"] = node_id
    st.session_state.fit_workflow = True


def _edit_data_node(node_id: str, config: dict) -> dict:
    st.markdown("#### Data node")
    dataset = st.selectbox(
        "Dataset",
        list(DATA_COMPONENTS),
        index=list(DATA_COMPONENTS).index(config["dataset"]),
        key=f"{node_id}-dataset",
    )
    old_parameters = config.get("parameters", {})
    if dataset == "Load tabular data":
        data_type = st.selectbox(
            "File format",
            ["csv", "json"],
            index=["csv", "json"].index(old_parameters.get("data_type", "csv")),
            key=f"{node_id}-file-format",
        )
        file_path = st.text_input(
            "File path",
            value=old_parameters.get("file_path", "data.csv"),
            key=f"{node_id}-file-path",
        )
        target = st.text_input(
            "Target column (optional)",
            value=old_parameters.get("target") or "",
            key=f"{node_id}-target-column",
        )
        return {
            "kind": "data",
            "dataset": dataset,
            "parameters": {
                "data_type": data_type,
                "file_path": file_path,
                "target": target.strip() or None,
            },
        }

    sample_count = st.slider(
        "Samples",
        50,
        5000,
        int(old_parameters.get("n_samples", 500)),
        step=50,
        key=f"{node_id}-samples",
    )
    random_state = st.number_input(
        "Random seed",
        min_value=0,
        max_value=2_147_483_647,
        value=int(old_parameters.get("random_state", 42)),
        step=1,
        key=f"{node_id}-random-state",
    )
    parameters = {"n_samples": sample_count, "random_state": random_state}

    if dataset == "Linear regression":
        feature_count = st.slider(
            "Features",
            1,
            20,
            int(old_parameters.get("n_features", 2)),
            key=f"{node_id}-linear-features",
        )
        noise = st.slider(
            "Noise",
            0.0,
            10.0,
            float(old_parameters.get("noise", 0.1)),
            step=0.1,
            key=f"{node_id}-linear-noise",
        )
        parameters.update(n_features=feature_count, noise=noise)
    elif dataset == "Classification":
        class_count = st.slider(
            "Classes",
            2,
            6,
            int(old_parameters.get("n_classes", 2)),
            key=f"{node_id}-classes",
        )
        minimum_features = max(2, class_count)
        default_features = max(
            minimum_features, int(old_parameters.get("n_features", minimum_features))
        )
        feature_count = st.slider(
            "Features",
            minimum_features,
            20,
            default_features,
            key=f"{node_id}-classification-features-{class_count}",
        )
        parameters.update(n_features=feature_count, n_classes=class_count)
    elif dataset == "Clustering blobs":
        feature_count = st.slider(
            "Features",
            2,
            20,
            int(old_parameters.get("n_features", 2)),
            key=f"{node_id}-blob-features",
        )
        cluster_count = st.slider(
            "Clusters",
            2,
            10,
            int(old_parameters.get("n_clusters", 3)),
            key=f"{node_id}-clusters",
        )
        parameters.update(n_features=feature_count, n_clusters=cluster_count)
    else:
        noise = st.slider(
            "Noise",
            0.0,
            0.5,
            float(old_parameters.get("noise", 0.1)),
            step=0.05,
            key=f"{node_id}-moons-noise",
        )
        parameters.update(n_features=2, noise=noise)

    return {"kind": "data", "dataset": dataset, "parameters": parameters}


def _edit_split_node(node_id: str, config: dict) -> dict:
    st.markdown("#### Train/test split")
    old_parameters = config.get("parameters", {})
    test_size = st.slider(
        "Test size",
        min_value=0.05,
        max_value=0.5,
        value=float(old_parameters.get("test_size", 0.2)),
        step=0.05,
        key=f"{node_id}-split-test-size",
    )
    random_state = st.number_input(
        "Random seed",
        min_value=0,
        max_value=2_147_483_647,
        value=int(old_parameters.get("random_state", 42)),
        step=1,
        key=f"{node_id}-split-random-state",
    )
    shuffle = st.toggle(
        "Shuffle data",
        value=bool(old_parameters.get("shuffle", True)),
        key=f"{node_id}-split-shuffle",
    )
    return {
        "kind": "split",
        "parameters": {
            "test_size": test_size,
            "random_state": random_state,
            "shuffle": shuffle,
        },
    }


def _edit_training_node(node_id: str, config: dict) -> dict:
    st.markdown("#### DL training")
    algorithms = list(DL_TRAINING_COMPONENTS)
    algorithm = st.selectbox(
        "Training method",
        algorithms,
        index=algorithms.index(config.get("algorithm"))
        if config.get("algorithm") in DL_TRAINING_COMPONENTS
        else 0,
        key=f"{node_id}-training-method",
    )
    component = DL_TRAINING_COMPONENTS[algorithm]
    old_parameters = (
        config.get("parameters", component["defaults"])
        if config.get("algorithm") == algorithm
        else component["defaults"]
    )
    epochs = st.number_input(
        "Epochs",
        min_value=1,
        max_value=10000,
        value=int(old_parameters.get("epochs", 100)),
        step=10,
        key=f"{node_id}-training-epochs",
    )
    parameters = {"epochs": epochs}
    if component["function"] == "train_MiniBatch":
        parameters["batch_size"] = st.number_input(
            "Batch size",
            min_value=1,
            max_value=4096,
            value=int(old_parameters.get("batch_size", 32)),
            step=1,
            key=f"{node_id}-training-batch-size",
        )
    return {
        "kind": "training",
        "algorithm": algorithm,
        "parameters": parameters,
    }


def _edit_loss_node(node_id: str, config: dict) -> dict:
    old_parameters = config.get("parameters", {})
    options = DL_LOSS_COMPONENT["options"]
    loss_name = st.selectbox(
        "Loss function",
        options,
        index=options.index(old_parameters.get("loss_function", "MSELoss"))
        if old_parameters.get("loss_function", "MSELoss") in options
        else 0,
        key=f"{node_id}-loss-function",
    )
    return {"kind": "loss", "parameters": {"loss_function": loss_name}}


def _edit_optimizer_node(node_id: str, config: dict) -> dict:
    old_parameters = config.get("parameters", {})
    options = DL_OPTIMIZER_COMPONENT["options"]
    optimizer_name = st.selectbox(
        "Optimizer",
        options,
        index=options.index(old_parameters.get("optimizer_function", "Adam"))
        if old_parameters.get("optimizer_function", "Adam") in options
        else 0,
        key=f"{node_id}-optimizer-function",
    )
    learning_rate = st.number_input(
        "Learning rate",
        min_value=0.000001,
        max_value=1.0,
        value=float(old_parameters.get("learning_rate", 0.001)),
        step=0.001,
        format="%.6f",
        key=f"{node_id}-optimizer-learning-rate",
    )
    return {
        "kind": "optimizer",
        "parameters": {
            "optimizer_function": optimizer_name,
            "learning_rate": learning_rate,
        },
    }


def _edit_validation_node(node_id: str, config: dict) -> dict:
    st.markdown("#### Model validation")
    old_parameters = config.get("parameters", DL_VALIDATION_COMPONENT["defaults"])
    features = st.text_input(
        "Validation features",
        value=old_parameters.get("features", "X_test"),
        key=f"{node_id}-validation-features",
    )
    targets = st.text_input(
        "Validation targets",
        value=old_parameters.get("targets", "y_test"),
        key=f"{node_id}-validation-targets",
    )
    model = st.text_input(
        "Model expression",
        value=old_parameters.get("model", "model"),
        key=f"{node_id}-validation-model",
    )
    criterion = st.text_input(
        "Loss expression",
        value=old_parameters.get("criterion", "criterion"),
        key=f"{node_id}-validation-criterion",
    )
    target_dtype = st.selectbox(
        "Target dtype",
        ["float32", "long"],
        index=["float32", "long"].index(
            old_parameters.get("target_dtype", "float32")
        )
        if old_parameters.get("target_dtype", "float32") in {"float32", "long"}
        else 0,
        key=f"{node_id}-validation-target-dtype",
    )
    return {
        "kind": "validation",
        "parameters": {
            "features": features,
            "targets": targets,
            "model": model,
            "criterion": criterion,
            "target_dtype": target_dtype,
        },
    }


def _edit_prediction_node(node_id: str, config: dict) -> dict:
    st.markdown("#### Model prediction")
    old_parameters = config.get("parameters", DL_PREDICTION_COMPONENT["defaults"])
    features = st.text_input(
        "Prediction features",
        value=old_parameters.get("features", "X_test"),
        key=f"{node_id}-prediction-features",
    )
    model = st.text_input(
        "Model expression",
        value=old_parameters.get("model", "model"),
        key=f"{node_id}-prediction-model",
    )
    result_name = st.text_input(
        "Result variable",
        value=old_parameters.get("result_name", "predictions"),
        key=f"{node_id}-prediction-result",
    )
    return {
        "kind": "prediction",
        "parameters": {
            "features": features,
            "model": model,
            "result_name": result_name,
        },
    }


def _has_multiclass_data(configs: dict) -> bool:
    return any(
        config["kind"] == "data"
        and config["dataset"] == "Classification"
        and config.get("parameters", {}).get("n_classes", 2) > 2
        for config in configs.values()
    )


def _edit_model_node(node_id: str, config: dict, configs: dict) -> dict:
    if config.get("family", "ML") == "DL":
        return _edit_dl_model_node(node_id, config)
    return _edit_ml_model_node(node_id, config, configs)


def _edit_ml_model_node(node_id: str, config: dict, configs: dict) -> dict:
    st.markdown("#### Model node")
    tasks = list(ML_MODEL_COMPONENTS)
    task = st.selectbox(
        "Problem type",
        tasks,
        index=tasks.index(config.get("task", "Regression")),
        key=f"{node_id}-task",
    )
    model_options = ML_MODEL_COMPONENTS[task]
    if task == "Classification" and _has_multiclass_data(configs):
        model_options = {
            name: component
            for name, component in model_options.items()
            if name != "Logistic regression (gradient descent)"
        }
    algorithm_key = f"{node_id}-algorithm-{task}"
    if st.session_state.get(algorithm_key) not in model_options:
        st.session_state[algorithm_key] = next(iter(model_options))
    algorithm = st.selectbox(
        "Algorithm",
        list(model_options),
        index=list(model_options).index(config.get("algorithm"))
        if config.get("algorithm") in model_options
        else 0,
        key=algorithm_key,
    )
    _, function_name = model_options[algorithm]
    parameters = _edit_model_parameters(node_id, function_name)
    return {
        "kind": "model",
        "family": "ML",
        "task": task,
        "algorithm": algorithm,
        "parameters": parameters,
    }


def _edit_dl_model_node(node_id: str, config: dict) -> dict:
    st.markdown("#### Deep-learning model")
    architecture_options = list(DL_MODEL_COMPONENTS)
    algorithm = st.selectbox(
        "Architecture",
        architecture_options,
        index=architecture_options.index(config.get("algorithm"))
        if config.get("algorithm") in DL_MODEL_COMPONENTS
        else 0,
        key=f"{node_id}-dl-architecture",
    )
    component = DL_MODEL_COMPONENTS[algorithm]
    docs_url = component.get("docs_url", "")
    if docs_url:
        st.link_button("Documentation", docs_url)
    else:
        st.caption("Documentation link not set yet.")
    if component["editor"] == "custom_nn":
        parameters = _edit_custom_nn_parameters(
            node_id,
            config.get("parameters", component["defaults"])
            if config.get("algorithm") == algorithm
            else component["defaults"],
        )
    elif component["editor"] == "feedforward":
        parameters = _edit_feedforward_parameters(
            node_id,
            config.get("parameters", component["defaults"])
            if config.get("algorithm") == algorithm
            else component["defaults"],
            algorithm,
        )
    else:
        raise ValueError(
            f"No settings editor is registered for {component['editor']!r}."
        )
    return {
        "kind": "model",
        "family": "DL",
        "algorithm": algorithm,
        "parameters": parameters,
    }


def _edit_custom_nn_parameters(node_id: str, old_parameters: dict) -> dict:
    layers = list(old_parameters.get("layers", []))
    layer_count = st.number_input(
        "Custom layers",
        min_value=0,
        max_value=20,
        value=len(layers),
        step=1,
        key=f"{node_id}-custom-layer-count",
    )
    layers = layers[:layer_count]
    while len(layers) < layer_count:
        layers.append({"layer_name": "", "input": "", "output": ""})

    for index, layer in enumerate(layers):
        with st.expander(f"Custom layer {index + 1}", expanded=True):
            layer["layer_name"] = st.text_input(
                "Layer name",
                value=layer.get("layer_name", ""),
                key=f"{node_id}-custom-layer-{index}-name",
            )
            input_column, output_column = st.columns(2)
            layer["input"] = input_column.text_input(
                "Input",
                value=layer.get("input", ""),
                key=f"{node_id}-custom-layer-{index}-input",
            )
            layer["output"] = output_column.text_input(
                "Output",
                value=layer.get("output", ""),
                key=f"{node_id}-custom-layer-{index}-output",
            )

    return {"layers": layers}


def _edit_feedforward_parameters(
    node_id: str,
    old_parameters: dict,
    architecture: str,
) -> dict:
    key_prefix = f"{node_id}-{architecture}"
    input_features = st.number_input(
        "Input features",
        min_value=1,
        max_value=4096,
        value=int(old_parameters.get("input_features", 2)),
        step=1,
        key=f"{key_prefix}-input-features",
    )
    output_features = st.number_input(
        "Output features",
        min_value=1,
        max_value=4096,
        value=int(old_parameters.get("output_features", 1)),
        step=1,
        key=f"{key_prefix}-output-features",
    )
    hidden_layers = list(old_parameters.get("hidden_layers", []))
    layer_count = st.number_input(
        "Hidden layers",
        min_value=0,
        max_value=8,
        value=len(hidden_layers),
        step=1,
        key=f"{key_prefix}-hidden-layer-count",
    )
    hidden_layers = hidden_layers[:layer_count]
    while len(hidden_layers) < layer_count:
        hidden_layers.append({"units": 16, "activation": "ReLU"})

    activation_options = ["ReLU", "Tanh", "Sigmoid", "GELU"]
    for index, layer in enumerate(hidden_layers):
        with st.expander(f"Hidden layer {index + 1}", expanded=True):
            units_column, activation_column = st.columns(2)
            layer["units"] = units_column.number_input(
                "Units",
                min_value=1,
                max_value=4096,
                value=int(layer.get("units", 16)),
                step=1,
                key=f"{key_prefix}-layer-{index}-units",
            )
            activation = layer.get("activation", "ReLU")
            layer["activation"] = activation_column.selectbox(
                "Activation",
                activation_options,
                index=activation_options.index(activation)
                if activation in activation_options
                else 0,
                key=f"{key_prefix}-layer-{index}-activation",
            )

    return {
        "input_features": input_features,
        "output_features": output_features,
        "hidden_layers": hidden_layers,
    }


def _edit_model_parameters(node_id: str, function_name: str) -> dict:
    parameters = {}
    if function_name in {
        "train_linear_model",
        "train_linear_model_with_gd",
        "train_knn",
        "train_decision_tree",
        "train_random_forest",
        "train_gradient_boosting",
        "train_svm",
        "train_naive_bayes",
        "train_logistic_model",
        "train_logistic_model_with_backpropagation",
    }:
        parameters.update(X_train="X", y_train="y")
    elif function_name in {"train_kmeans", "train_dbscan"}:
        parameters["X"] = "X"

    if function_name in {
        "train_linear_model_with_gd",
        "train_logistic_model_with_backpropagation",
    }:
        parameters["lr"] = st.number_input(
            "Learning rate",
            min_value=0.0001,
            max_value=1.0,
            value=0.01,
            step=0.01,
            key=f"{node_id}-learning-rate",
        )
        parameters["epochs"] = st.slider(
            "Epochs", 100, 5000, 1000, step=100, key=f"{node_id}-epochs"
        )
    elif function_name == "train_knn":
        parameters["n_neighbors"] = st.slider(
            "Neighbors", 1, 50, 5, key=f"{node_id}-neighbors"
        )
    elif function_name == "train_decision_tree":
        parameters["criterion"] = st.selectbox(
            "Split criterion",
            ["gini", "entropy", "log_loss"],
            key=f"{node_id}-tree-criterion",
        )
        depth = st.slider(
            "Maximum depth (0 = unlimited)",
            0,
            30,
            0,
            key=f"{node_id}-tree-depth",
        )
        parameters["max_depth"] = depth or None
    elif function_name == "train_random_forest":
        parameters["n_estimators"] = st.slider(
            "Trees", 10, 500, 100, step=10, key=f"{node_id}-trees"
        )
        parameters["criterion"] = st.selectbox(
            "Split criterion",
            ["gini", "entropy", "log_loss"],
            key=f"{node_id}-forest-criterion",
        )
    elif function_name == "train_gradient_boosting":
        parameters["n_estimators"] = st.slider(
            "Boosting stages", 10, 500, 100, step=10, key=f"{node_id}-stages"
        )
        parameters["learning_rate"] = st.number_input(
            "Learning rate",
            min_value=0.001,
            max_value=1.0,
            value=0.1,
            step=0.01,
            key=f"{node_id}-boosting-rate",
        )
        parameters["max_depth"] = st.slider(
            "Tree depth", 1, 10, 3, key=f"{node_id}-boosting-depth"
        )
    elif function_name == "train_svm":
        parameters["kernel"] = st.selectbox(
            "Kernel",
            ["linear", "rbf", "poly", "sigmoid"],
            key=f"{node_id}-kernel",
        )
        parameters["C"] = st.number_input(
            "Regularization (C)",
            min_value=0.01,
            max_value=100.0,
            value=1.0,
            step=0.1,
            key=f"{node_id}-regularization",
        )
    elif function_name == "train_naive_bayes":
        parameters["model_type"] = st.selectbox(
            "Naive Bayes variant",
            ["gaussian", "multinomial", "bernoulli"],
            key=f"{node_id}-naive-bayes-type",
        )
    elif function_name == "train_kmeans":
        parameters["n_clusters"] = st.slider(
            "Clusters", 2, 10, 3, key=f"{node_id}-kmeans-clusters"
        )
    elif function_name == "train_dbscan":
        parameters["eps"] = st.number_input(
            "Neighborhood radius",
            min_value=0.01,
            max_value=10.0,
            value=0.5,
            step=0.1,
            key=f"{node_id}-dbscan-eps",
        )
        parameters["min_samples"] = st.slider(
            "Minimum samples", 2, 50, 5, key=f"{node_id}-dbscan-min-samples"
        )
    return parameters


def _ordered_node_ids(state: StreamlitFlowState, configs: dict) -> list[str]:
    node_ids = [node.id for node in state.nodes if node.id in configs]
    order = {node_id: index for index, node_id in enumerate(node_ids)}
    outgoing = {node_id: [] for node_id in node_ids}
    indegree = {node_id: 0 for node_id in node_ids}

    for edge in state.edges:
        if edge.source in outgoing and edge.target in indegree:
            outgoing[edge.source].append(edge.target)
            indegree[edge.target] += 1

    ready = sorted(
        (node_id for node_id, count in indegree.items() if count == 0),
        key=order.get,
    )
    ordered = []
    while ready:
        node_id = ready.pop(0)
        ordered.append(node_id)
        for target in outgoing[node_id]:
            indegree[target] -= 1
            if indegree[target] == 0:
                ready.append(target)
                ready.sort(key=order.get)

    if len(ordered) != len(node_ids):
        raise ValueError("The workflow contains a cycle. Remove an edge to generate code.")
    return ordered


def _build_schema(state: StreamlitFlowState, configs: dict) -> dict:
    components = []
    for node_id in _ordered_node_ids(state, configs):
        config = configs[node_id]
        if config["kind"] == "custom":
            components.append({"code": config.get("code", "")})
        elif config["kind"] == "data":
            module_name, function_name = DATA_COMPONENTS[config["dataset"]]
            components.append(
                {
                    "module": module_name,
                    "function": function_name,
                    "parameters": config["parameters"],
                }
            )
        elif config["kind"] == "split":
            components.append(
                {
                    "module": DATA_SPLIT_COMPONENT["module"],
                    "function": DATA_SPLIT_COMPONENT["function"],
                    "parameters": config["parameters"],
                }
            )
        elif config["kind"] == "training":
            training_component = DL_TRAINING_COMPONENTS[config["algorithm"]]
            components.append(
                {
                    "module": training_component["module"],
                    "function": training_component["function"],
                    "parameters": config["parameters"],
                }
            )
        elif config["kind"] in {"loss", "optimizer", "validation", "prediction"}:
            component = {
                "loss": DL_LOSS_COMPONENT,
                "optimizer": DL_OPTIMIZER_COMPONENT,
                "validation": DL_VALIDATION_COMPONENT,
                "prediction": DL_PREDICTION_COMPONENT,
            }[config["kind"]]
            components.append(
                {
                    "module": component["module"],
                    "function": component["function"],
                    "parameters": config["parameters"],
                }
            )
        elif config["kind"] == "model":
            if config.get("family", "ML") == "DL":
                model_component = DL_MODEL_COMPONENTS[config["algorithm"]]
                module_name = model_component["module"]
                function_name = model_component["function"]
            else:
                module_name, function_name = ML_MODEL_COMPONENTS[
                    config["task"]
                ][config["algorithm"]]
            components.append(
                {
                    "module": module_name,
                    "function": function_name,
                    "parameters": config["parameters"],
                }
            )
    return {"components": components}


def main() -> None:
    st.set_page_config(
        page_title="ML Algorithms Studio",
        page_icon=":material/account_tree:",
        layout="wide",
    )
    _initialize_session()

    st.title("ML Algorithms Studio")
    st.caption("Build a model pipeline by connecting nodes, then edit its generated code.")
    workflow_tab, editor_tab, schema_tab = st.tabs(
        ["Workflow canvas", "Code editor", "JSON schema"]
    )

    with workflow_tab:
        with st.container(border=True):
            st.markdown("#### Add a node")
            data_column, model_column, training_column, code_column = st.columns(4)
            with data_column:
                st.badge("Data", icon=":material/database:", color="blue")
                if st.button(
                    "Generate",
                    key="add-data-node",
                    icon=":material/add:",
                    width="stretch",
                    help="Add a synthetic data source",
                ):
                    _add_node("data")
                    st.rerun()
                if st.button(
                    "Load file",
                    key="add-data-loader-node",
                    icon=":material/upload_file:",
                    width="stretch",
                    help="Add a CSV or JSON data source",
                ):
                    _add_node("data", dataset="Load tabular data")
                    st.rerun()
                if st.button(
                    "Split",
                    key="add-data-split-node",
                    icon=":material/call_split:",
                    width="stretch",
                    help="Add a train/test split after the data source",
                ):
                    _add_node("split")
                    st.rerun()
            with model_column:
                st.badge("Models", icon=":material/neurology:", color="violet")
                if st.button(
                    "ML model",
                    key="add-ml-model-node",
                    icon=":material/insights:",
                    width="stretch",
                ):
                    _add_node("model", family="ML")
                    st.rerun()
                if st.button(
                    "DL model",
                    key="add-dl-model-node",
                    icon=":material/memory:",
                    width="stretch",
                ):
                    _add_node("model", family="DL")
                    st.rerun()
            with training_column:
                st.badge("Training", icon=":material/play_arrow:", color="green")
                if st.button(
                    "DL training",
                    key="add-dl-training-node",
                    icon=":material/fitness_center:",
                    width="stretch",
                    help="Add a full-batch, mini-batch, or stochastic training loop",
                ):
                    _add_node("training")
                    st.rerun()
                if st.button(
                    "Loss",
                    key="add-dl-loss-node",
                    icon=":material/functions:",
                    width="stretch",
                    help="Add a PyTorch loss function",
                ):
                    _add_node("loss")
                    st.rerun()
                if st.button(
                    "Optimizer",
                    key="add-dl-optimizer-node",
                    icon=":material/tune:",
                    width="stretch",
                    help="Add a PyTorch optimizer",
                ):
                    _add_node("optimizer")
                    st.rerun()
            with code_column:
                st.badge("Inference & code", icon=":material/insights:", color="orange")
                if st.button(
                    "Validate",
                    key="add-dl-validation-node",
                    icon=":material/check_circle:",
                    width="stretch",
                    help="Evaluate a model against held-out data",
                ):
                    _add_node("validation")
                    st.rerun()
                if st.button(
                    "Predict",
                    key="add-dl-prediction-node",
                    icon=":material/query_stats:",
                    width="stretch",
                    help="Generate predictions from a model",
                ):
                    _add_node("prediction")
                    st.rerun()
                if st.button(
                    "Custom code",
                    key="add-custom-code-node",
                    icon=":material/add:",
                    width="stretch",
                ):
                    _add_node("custom")
                    st.rerun()

        settings_column, canvas_column = st.columns([1, 2.2])
        configs = st.session_state.node_configs
        workflow_state = st.session_state.workflow_state
        live_node_ids = [node.id for node in workflow_state.nodes if node.id in configs]
        active_node_id = st.session_state.active_node_id
        if active_node_id not in live_node_ids:
            active_node_id = live_node_ids[0] if live_node_ids else None
            st.session_state.active_node_id = active_node_id
        selector_key = "active-node-selector"
        pending_node_id = st.session_state.pop("pending_node_selection", None)
        if pending_node_id in live_node_ids:
            st.session_state[selector_key] = pending_node_id
        elif st.session_state.get(selector_key) not in live_node_ids:
            st.session_state[selector_key] = active_node_id
        if live_node_ids:
            previous_active_node_id = active_node_id
            active_node_id = st.selectbox(
                "Selected node",
                live_node_ids,
                format_func=lambda node_id: _node_label(configs[node_id]),
                key=selector_key,
            )
            st.session_state.active_node_id = active_node_id
            if active_node_id != previous_active_node_id:
                workflow_state.selected_id = active_node_id
                st.session_state.last_flow_selection = active_node_id
                for node in workflow_state.nodes:
                    node.selected = node.id == active_node_id
                _touch_workflow_state(workflow_state)
        active_config = configs.get(active_node_id)

        with settings_column:
            if active_config is None:
                st.info("Select a node on the canvas to edit its settings.")
            elif active_config["kind"] == "data":
                configs[active_node_id] = _edit_data_node(
                    active_node_id, active_config
                )
            elif active_config["kind"] == "model":
                configs[active_node_id] = _edit_model_node(
                    active_node_id, active_config, configs
                )
            elif active_config["kind"] == "split":
                configs[active_node_id] = _edit_split_node(
                    active_node_id, active_config
                )
            elif active_config["kind"] == "training":
                configs[active_node_id] = _edit_training_node(
                    active_node_id, active_config
                )
            elif active_config["kind"] == "loss":
                configs[active_node_id] = _edit_loss_node(
                    active_node_id, active_config
                )
            elif active_config["kind"] == "optimizer":
                configs[active_node_id] = _edit_optimizer_node(
                    active_node_id, active_config
                )
            elif active_config["kind"] == "validation":
                configs[active_node_id] = _edit_validation_node(
                    active_node_id, active_config
                )
            elif active_config["kind"] == "prediction":
                configs[active_node_id] = _edit_prediction_node(
                    active_node_id, active_config
                )
            else:
                st.markdown("#### Custom code node")
                configs[active_node_id]["code"] = st.text_area(
                    "Node source",
                    value=active_config.get("code", ""),
                    height=240,
                    key=f"{active_node_id}-source",
                )

            if active_config is not None and st.button(
                "Delete selected node", key="delete-selected-node"
            ):
                state = st.session_state.workflow_state
                state.nodes = [node for node in state.nodes if node.id != active_node_id]
                state.edges = [
                    edge
                    for edge in state.edges
                    if edge.source != active_node_id and edge.target != active_node_id
                ]
                configs.pop(active_node_id, None)
                _touch_workflow_state(state)
                st.session_state.active_node_id = (
                    state.nodes[0].id if state.nodes else None
                )
                state.selected_id = None
                st.session_state.last_flow_selection = None
                st.session_state.fit_workflow = True
                st.rerun()

        with canvas_column:
            st.markdown("#### Connect the nodes in execution order")
            st.caption(
                "Drag nodes to arrange the canvas; connect handles to define code order. "
                "Unconnected nodes follow their creation order."
            )
            state = st.session_state.workflow_state
            content_changed = False
            for node in state.nodes:
                config = configs.get(node.id)
                if config is not None:
                    content = _node_content(config)
                    if node.data.get("content") != content:
                        node.data["content"] = content
                        content_changed = True
            if content_changed:
                _touch_workflow_state(state)

            submitted_state = state
            returned_state = streamlit_flow(
                "ml-algorithm-workflow",
                state,
                height=560,
                fit_view=st.session_state.fit_workflow,
                get_node_on_click=True,
                enable_node_menu=True,
                enable_edge_menu=True,
                allow_new_edges=True,
                show_minimap=True,
                hide_watermark=True,
                min_zoom=0.25,
            )
            state = (
                submitted_state
                if returned_state.timestamp < submitted_state.timestamp
                else returned_state
            )
            st.session_state.workflow_state = state
            st.session_state.fit_workflow = False
            live_ids = {node.id for node in state.nodes}
            st.session_state.node_configs = {
                node_id: config
                for node_id, config in configs.items()
                if node_id in live_ids
            }
            last_flow_selection = st.session_state.last_flow_selection
            if state.selected_id != last_flow_selection:
                st.session_state.last_flow_selection = state.selected_id
                if state.selected_id in live_ids:
                    if state.selected_id != active_node_id:
                        st.session_state.pending_node_selection = state.selected_id
                        st.rerun()
            if st.session_state.active_node_id not in live_ids:
                st.session_state.active_node_id = (
                    state.nodes[0].id if state.nodes else None
                )
                st.session_state.fit_workflow = True
                st.rerun()

        if st.button("Generate code from workflow", type="primary"):
            try:
                schema = _build_schema(
                    st.session_state.workflow_state,
                    st.session_state.node_configs,
                )
                generated_code = generate_code(schema)
            except (TypeError, ValueError) as error:
                st.error(str(error))
            else:
                st.session_state.generated_schema = schema
                st.session_state.generated_code = generated_code
                st.session_state.code_editor = generated_code
                st.success("Code generated. Open the Code editor tab to review or edit it.")

    with editor_tab:
        st.markdown("### Python source")
        st.caption(
            "Edit this source directly. Regenerating from the workflow replaces these edits."
        )
        if st.button(
            "Restore latest workflow output",
            disabled=not st.session_state.generated_code,
        ):
            st.session_state.code_editor = st.session_state.generated_code
        edited_code = st.text_area(
            "Generated and editable Python code",
            key="code_editor",
            height=620,
            label_visibility="collapsed",
        )
        st.download_button(
            "Download Python file",
            data=edited_code,
            file_name="generated_model.py",
            mime="text/x-python",
        )

    with schema_tab:
        st.markdown("### Workflow schema")
        schema = st.session_state.generated_schema
        if schema is None:
            st.info("Generate code from the workflow to create its JSON schema.")
        else:
            schema_json = json.dumps(schema, indent=2)
            st.code(schema_json, language="json")
            st.download_button(
                "Download JSON schema",
                data=schema_json,
                file_name="model_schema.json",
                mime="application/json",
            )


if __name__ == "__main__":
    main()
