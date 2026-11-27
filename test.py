from pathlib import Path

from code_generator import generate_code_from_schema

code = generate_code_from_schema("model_schema.json")
Path("generated_model.py").write_text(code, encoding="utf-8")