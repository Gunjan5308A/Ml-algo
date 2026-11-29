def load_data(data_type="csv", file_path="data.csv", target=None):
    """Generate code to load a CSV or JSON file into X and optionally y."""
    if data_type not in {"csv", "json"}:
        raise ValueError("data_type must be either 'csv' or 'json'.")
    if not isinstance(file_path, str) or not file_path.strip():
        raise ValueError("file_path must be a non-empty string.")
    if target is not None and (not isinstance(target, str) or not target.strip()):
        raise ValueError("target must be None or a non-empty column name.")

    read_function = f"read_{data_type}"
    code = f"""import pandas as pd

df = pd.{read_function}({file_path!r})
"""
    if target is None:
        code += "X = df.to_numpy()\ny = None"
    else:
        code += (
            f"X = df.drop(columns=[{target!r}]).to_numpy()\n"
            f"y = df[{target!r}].to_numpy()"
        )
    return code



def train_test_split(test_size=0.2, random_state=42, shuffle=True):

    code = f"""
from sklearn.model_selection import train_test_split

# Split dataset
X, X_test, y, y_test = train_test_split(
    X,
    y,
    test_size={test_size},
    random_state={random_state},
    shuffle={shuffle}
)"""
    return code