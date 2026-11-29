import ast
import unittest

from code_generator import generate_code


class CodeGeneratorImportTests(unittest.TestCase):
    def test_hoists_imports_and_separates_component_bodies(self):
        source = generate_code(
            {
                "components": [
                    {
                        "code": (
                            "value = 1\n"
                            "import math\n"
                            "rounded = math.ceil(value)"
                        )
                    },
                    {
                        "code": (
                            "from pathlib import (\n"
                            "    Path,\n"
                            ")\n"
                            "path = Path('model.py')"
                        )
                    },
                    {
                        "code": (
                            "def current_directory():\n"
                            "    import os\n"
                            "    return os.getcwd()"
                        )
                    },
                ]
            }
        )

        parsed = ast.parse(source)
        self.assertIsInstance(parsed.body[0], ast.Import)
        self.assertIsInstance(parsed.body[1], ast.ImportFrom)
        self.assertEqual(
            ast.unparse(parsed.body[0]),
            "import math",
        )
        self.assertIn("from pathlib import (\n    Path,\n)", source)
        self.assertIn("rounded = math.ceil(value)\n\npath =", source)
        self.assertIn("    import os", source)
        self.assertLess(source.index("import math"), source.index("value = 1"))

    def test_future_imports_stay_before_other_imports(self):
        source = generate_code(
            {
                "components": [
                    {"code": "import math\nvalue = 1"},
                    {"code": "from __future__ import annotations\n"},
                ]
            }
        )

        parsed = ast.parse(source)
        self.assertIsInstance(parsed.body[0], ast.ImportFrom)
        self.assertEqual(parsed.body[0].module, "__future__")
        self.assertIsInstance(parsed.body[1], ast.Import)

    def test_invalid_custom_code_is_preserved(self):
        source = generate_code(
            {"components": [{"code": "import os\nif ("}]}
        )

        self.assertEqual(source, "import os\nif (")


if __name__ == "__main__":
    unittest.main()
