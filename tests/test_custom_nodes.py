import ast
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from DL.CustomNN import (
    generate_custom_nn,
    loss_function,
    optimizer_function,
)
from DL.predict import generate_predictions
from DL.validate import validate_model
from code_generator import generate_code
from data.data_loader import load_data, train_test_split
from streamlit_app import _build_schema


APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class CustomNodeTests(unittest.TestCase):
    def test_data_loader_generates_csv_and_json_code(self):
        csv_code = load_data("csv", "training data.csv", "label")
        json_code = load_data("json", "records.json")

        ast.parse(csv_code)
        ast.parse(json_code)
        self.assertIn("pd.read_csv('training data.csv')", csv_code)
        self.assertIn("df.drop(columns=['label'])", csv_code)
        self.assertIn("y = df['label'].to_numpy()", csv_code)
        self.assertIn("pd.read_json('records.json')", json_code)
        self.assertIn("y = None", json_code)

    def test_data_loader_rejects_unknown_file_format(self):
        with self.assertRaises(ValueError):
            load_data("parquet", "records.parquet")

    def test_train_test_split_generates_lowercase_target_variables(self):
        source = train_test_split(test_size=0.25, random_state=5, shuffle=False)

        ast.parse(source)
        self.assertIn("X, X_test, y, y_test = train_test_split(", source)
        self.assertIn("test_size=0.25", source)
        self.assertNotIn("Y,", source)

    def test_custom_nn_formats_optional_arguments(self):
        source = generate_custom_nn(
            [
                {
                    "layer_name": "nn.Linear",
                    "input": "features",
                    "output": "units",
                },
                {
                    "layer_name": "nn.Linear",
                    "input": "features",
                    "output": "None",
                },
                {
                    "layer_name": "nn.ReLU",
                    "input": "None",
                    "output": "ignored",
                },
            ]
        )

        ast.parse(source)
        self.assertIn("nn.Linear(features, units)", source)
        self.assertIn("nn.Linear(features)", source)
        self.assertIn("nn.ReLU()", source)
        self.assertNotIn("ignored", source)

    def test_data_loader_is_available_in_generated_schema(self):
        source = generate_code(
            {
                "components": [
                    {
                        "module": "data.data_loader",
                        "function": "load_data",
                        "parameters": {
                            "data_type": "csv",
                            "file_path": "data.csv",
                            "target": "label",
                        },
                    }
                ]
            }
        )
        self.assertIn("pd.read_csv('data.csv')", source)

    def test_custom_nn_is_available_in_generated_schema(self):
        source = generate_code(
            {
                "components": [
                    {
                        "module": "DL.CustomNN",
                        "function": "generate_custom_nn",
                        "parameters": {
                            "layers": [
                                {
                                    "layer_name": "nn.Linear",
                                    "input": "features",
                                    "output": "None",
                                }
                            ]
                        },
                    }
                ]
            }
        )
        self.assertIn("nn.Linear(features)", source)

    def test_loss_and_optimizer_templates_generate_valid_code(self):
        loss_code = loss_function("MSELoss")
        optimizer_code = optimizer_function("Adam", 0.005)

        ast.parse(loss_code)
        ast.parse(optimizer_code)
        self.assertIn("criterion = nn.MSELoss()", loss_code)
        self.assertIn("optimizer = torch.optim.Adam", optimizer_code)
        self.assertIn("lr=0.005", optimizer_code)
        with self.assertRaises(ValueError):
            loss_function("UnknownLoss")
        with self.assertRaises(ValueError):
            optimizer_function("UnknownOptimizer", 0.001)

    def test_validation_and_prediction_templates_generate_valid_code(self):
        validation_code = validate_model(target_dtype="long")
        prediction_code = generate_predictions(
            features="new_features",
            result_name="new_predictions",
        )

        ast.parse(validation_code)
        ast.parse(prediction_code)
        self.assertIn("model.eval()", validation_code)
        self.assertIn("torch.no_grad()", validation_code)
        self.assertIn("dtype=torch.long", validation_code)
        self.assertIn("model.eval()", prediction_code)
        self.assertIn(
            "new_predictions = prediction_output.detach().cpu().numpy()",
            prediction_code,
        )
        with self.assertRaises(ValueError):
            generate_predictions(result_name="not a valid name")

    def test_dl_training_templates_are_registered_and_use_lowercase_target(self):
        for function_name, parameters in (
            ("full_batch", {"epochs": 10}),
            ("train_MiniBatch", {"epochs": 10, "batch_size": 4}),
            ("train_SGD", {"epochs": 10}),
        ):
            source = generate_code(
                {
                    "components": [
                        {
                            "module": "DL.train",
                            "function": function_name,
                            "parameters": parameters,
                        }
                    ]
                }
            )
            ast.parse(source)
            self.assertIn("torch.tensor(\n    y,", source)
            self.assertNotIn("Y_tensor", source)

    def test_workflow_renders_custom_data_loader_settings(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        app.selectbox(key="data-1-dataset").select("Load tabular data").run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.selectbox(key="data-1-file-format").options, ["csv", "json"])
        self.assertEqual(app.text_input(key="data-1-file-path").value, "data.csv")
        self.assertEqual(app.text_input(key="data-1-target-column").value, "")

    def test_workflow_renders_custom_nn_layer_settings(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        next(
            button for button in app.button if button.key == "add-dl-model-node"
        ).click().run()
        node_id = app.session_state["active_node_id"]
        app.selectbox(key=f"{node_id}-dl-architecture").select(
            "Custom neural network"
        ).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(
            app.text_input(key=f"{node_id}-custom-layer-0-name").value,
            "nn.Linear",
        )
        self.assertEqual(
            app.text_input(key=f"{node_id}-custom-layer-0-input").value,
            "input_features",
        )
        self.assertEqual(
            app.text_input(key=f"{node_id}-custom-layer-0-output").value,
            "output_features",
        )

    def test_split_node_is_inserted_before_existing_model(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        app.button(key="add-data-split-node").click().run()

        schema = _build_schema(
            app.session_state["workflow_state"],
            app.session_state["node_configs"],
        )
        self.assertEqual(
            [component.get("function") for component in schema["components"]],
            ["linear_data_generator", "train_test_split", "train_linear_model"],
        )
        source = generate_code(schema)
        self.assertIn("X, X_test, y, y_test = train_test_split(", source)

    def test_dl_training_node_uses_training_component(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        app.button(key="add-dl-training-node").click().run()

        schema = _build_schema(
            app.session_state["workflow_state"],
            app.session_state["node_configs"],
        )
        self.assertEqual(schema["components"][-1]["module"], "DL.train")
        self.assertEqual(schema["components"][-1]["function"], "full_batch")
        self.assertIn("epochs = 100", generate_code(schema))

    def test_loss_optimizer_validation_and_prediction_nodes_generate_schema(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        for key in (
            "add-dl-loss-node",
            "add-dl-optimizer-node",
            "add-dl-validation-node",
            "add-dl-prediction-node",
        ):
            app.button(key=key).click().run()

        schema = _build_schema(
            app.session_state["workflow_state"],
            app.session_state["node_configs"],
        )
        self.assertEqual(
            [
                (component["module"], component["function"])
                for component in schema["components"][-4:]
            ],
            [
                ("DL.CustomNN", "loss_function"),
                ("DL.CustomNN", "optimizer_function"),
                ("DL.validate", "validate_model"),
                ("DL.predict", "generate_predictions"),
            ],
        )
        ast.parse(generate_code(schema))


if __name__ == "__main__":
    unittest.main()
