import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    log_loss,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def score_binary_probabilities(
    y_true: pd.Series, probabilities: np.ndarray
) -> dict[str, float]:
    probabilities = np.asarray(probabilities, dtype=float).reshape(-1)
    if len(y_true) != len(probabilities):
        raise ValueError("y_true and probabilities must have the same number of rows")
    if not np.isfinite(probabilities).all() or (
        (probabilities < 0) | (probabilities > 1)
    ).any():
        raise ValueError("probabilities must be finite values between 0 and 1")

    return {
        "ROC AUC": roc_auc_score(y_true, probabilities),
        "PR AUC": average_precision_score(y_true, probabilities),
        "Log Loss": log_loss(y_true, probabilities),
        "Brier Score": brier_score_loss(y_true, probabilities),
    }


def fit_logistic_baseline(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_validation: pd.DataFrame,
    y_validation: pd.Series,
) -> tuple[Pipeline, np.ndarray, dict[str, float]]:
    numeric_columns = X_train.select_dtypes(include="number").columns.tolist()
    categorical_columns = [
        column for column in X_train.columns if column not in numeric_columns
    ]

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric_columns,
            ),
            (
                "categorical",
                Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical_columns,
            ),
        ],
        remainder="drop",
    )
    model = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )
    model.fit(X_train, y_train)
    probabilities = model.predict_proba(X_validation)[:, 1]
    return model, probabilities, score_binary_probabilities(
        y_validation, probabilities
    )
