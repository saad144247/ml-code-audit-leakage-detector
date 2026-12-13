"""Shared pytest fixtures for ML code audit tests."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def leaky_code_snippet() -> str:
    """Sample ML script fitting StandardScaler before train_test_split and using accuracy_score only."""
    return """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

df = pd.read_csv("data.csv")
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df[["f1", "f2"]])
X_train, X_test, y_train, y_test = train_test_split(X_scaled, df["target"], test_size=0.2)
acc = accuracy_score(y_test, [0] * len(y_test))
""".strip()


@pytest.fixture
def clean_code_snippet() -> str:
    """Sample ML script splitting first and fitting StandardScaler only on training data."""
    return """
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score

df = pd.read_csv("data.csv")
X_train, X_test, y_train, y_test = train_test_split(
    df[["f1", "f2"]], df["target"], test_size=0.2, random_state=42
)
scaler = StandardScaler()
scaler.fit(X_train)
X_train_scaled = scaler.transform(X_train)
X_test_scaled = scaler.transform(X_test)
f1 = f1_score(y_test, [0] * len(y_test), zero_division=0)
acc = accuracy_score(y_test, [0] * len(y_test))
""".strip()


@pytest.fixture
def leaky_tabular_df() -> pd.DataFrame:
    """Tabular dataset with a direct target leak, a high-cardinality ID column, and normal features."""
    rng = np.random.default_rng(123)
    n = 200
    target = rng.integers(0, 2, size=n)
    return pd.DataFrame(
        {
            "row_uuid": [f"uid-{i}" for i in range(n)],
            "leaked_target_proxy": target.astype(float) + rng.normal(0.0, 0.01, size=n),
            "normal_feature": rng.normal(0.0, 1.0, size=n),
            "target": target,
        }
    )