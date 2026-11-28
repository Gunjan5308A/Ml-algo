import ast
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from DL.NN import generate_feedforward_model


APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"


class FeedForwardModelTests(unittest.TestCase):
    def test_generates_layers_from_settings(self):
        source = generate_feedforward_model(
            input_features=3,
            output_features=2,
            hidden_layers=[
                {"units": 24, "activation": "GELU"},
                {"units": 12, "activation": "Tanh"},
            ],
        )

        ast.parse(source)
        self.assertIn("nn.Linear(3, 24)", source)
        self.assertIn("nn.GELU()", source)
        self.assertIn("nn.Linear(12, 2)", source)

    def test_rejects_unsupported_activation(self):
        with self.assertRaises(ValueError):
            generate_feedforward_model(
                hidden_layers=[{"units": 8, "activation": "Unknown"}]
            )

    def test_dl_node_settings_edit_and_generate_code(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        next(
            button for button in app.button if button.label == "Add DL model node"
        ).click().run()

        node_id = app.session_state["active_node_id"]
        config = app.session_state["node_configs"][node_id]
        self.assertEqual(config["family"], "DL")
        layer_units = [
            widget for widget in app.number_input if widget.label == "Units"
        ]
        self.assertEqual(len(layer_units), 2)
        layer_units[0].set_value(32).run()
        next(
            widget for widget in app.number_input if widget.label == "Hidden layers"
        ).set_value(3).run()
        parameters = app.session_state["node_configs"][node_id]["parameters"]
        self.assertEqual(len(parameters["hidden_layers"]), 3)

        next(
            button
            for button in app.button
            if button.label == "Generate code from workflow"
        ).click().run()

        self.assertIn("nn.Linear(2, 32)", app.session_state["generated_code"])
        self.assertIn("nn.Linear(8, 16)", app.session_state["generated_code"])
        self.assertEqual(
            app.session_state["generated_schema"]["components"][-1]["module"],
            "DL.NN",
        )

    def test_ml_node_uses_existing_component_registry(self):
        app = AppTest.from_file(str(APP_PATH)).run()
        next(
            button for button in app.button if button.label == "Add ML model node"
        ).click().run()

        node_id = app.session_state["active_node_id"]
        config = app.session_state["node_configs"][node_id]
        self.assertEqual(config["family"], "ML")
        next(
            button
            for button in app.button
            if button.label == "Generate code from workflow"
        ).click().run()
        self.assertEqual(
            app.session_state["generated_schema"]["components"][-1]["module"],
            "algorithms.regression",
        )


if __name__ == "__main__":
    unittest.main()
