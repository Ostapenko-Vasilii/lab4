from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from grader_contracts.ensembles import EnsembleInput, EnsembleResult

KNOWN_CATEGORICAL_COLS = {
    "Account_Balance",
    "Payment_Status_of_Previous_Credit",
    "Purpose",
    "Value_Savings_Stocks",
    "Length_of_current_employment",
    "Sex_Marital_Status",
    "Guarantors",
    "Most_valuable_available_asset",
    "Concurrent_Credits",
    "Type_of_apartment",
    "Occupation",
    "Telephone",
    "Foreign_Worker",
}


def _to_dataframe(features: object) -> pd.DataFrame:
    if isinstance(features, pd.DataFrame):
        return features.copy()
    arr = np.asarray(features)
    return pd.DataFrame(arr, columns=[f"f_{i}" for i in range(arr.shape[1])])


def _add_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    if {"Credit_Amount", "Duration_of_Credit_monthly"}.issubset(out.columns):
        duration = np.maximum(out["Duration_of_Credit_monthly"].astype(float), 1.0)
        amount = np.maximum(out["Credit_Amount"].astype(float), 0.0)
        out["Monthly_Payment"] = amount / duration
        out["Log_Credit_Amount"] = np.log1p(amount)
    if {"Credit_Amount", "Age_years"}.issubset(out.columns):
        age = np.maximum(out["Age_years"].astype(float), 1.0)
        out["Credit_Per_Age"] = out["Credit_Amount"].astype(float) / age
    return out


def _detect_columns(train_df: pd.DataFrame) -> tuple[list[str], list[str]]:
    cat_cols: list[str] = []
    num_cols: list[str] = []

    for col in train_df.columns:
        is_object = not pd.api.types.is_numeric_dtype(train_df[col])
        is_known_cat = col in KNOWN_CATEGORICAL_COLS
        is_low_card_code = (
            col.startswith("f_")
            and pd.api.types.is_integer_dtype(train_df[col])
            and train_df[col].nunique(dropna=True) <= 10
        )
        if is_object or is_known_cat or is_low_card_code:
            cat_cols.append(col)
        else:
            num_cols.append(col)

    return num_cols, cat_cols


def build_model(train_df: pd.DataFrame, seed: int) -> Pipeline:
    num_cols, cat_cols = _detect_columns(train_df)

    transformers = []
    if num_cols:
        transformers.append(
            ("num", SimpleImputer(strategy="median"), num_cols)
        )

    if cat_cols:
        cat_pipe = Pipeline(
            steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("ohe", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
            ]
        )
        transformers.append(("cat", cat_pipe, cat_cols))

    preprocessor = ColumnTransformer(transformers=transformers, remainder="drop")

    model = GradientBoostingClassifier(
        n_estimators=150,
        learning_rate=0.04,
        max_depth=3,
        min_samples_leaf=5,
        subsample=0.8,
        random_state=seed,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", model),
        ]
    )


def run_ensemble_experiment(data: EnsembleInput) -> EnsembleResult:
    x_train = _add_domain_features(_to_dataframe(data.train_features))
    x_test = _add_domain_features(_to_dataframe(data.test_features))
    y_train = np.asarray(data.train_target).ravel()
    y_test = np.asarray(data.test_target).ravel()

    pipeline = build_model(x_train, seed=data.random_seed)
    pipeline.fit(x_train, y_train)

    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predictions = (probabilities >= 0.5).astype(int)

    return EnsembleResult(
        model_name="GradientBoostingClassifier (lr=0.04, depth=3, OHE + FE)",
        probabilities=probabilities,
        predictions=predictions,
        roc_auc=float(roc_auc_score(y_test, probabilities)),
        accuracy=float(accuracy_score(y_test, predictions)),
        precision=float(precision_score(y_test, predictions, zero_division=0)),
        recall=float(recall_score(y_test, predictions, zero_division=0)),
        f1=float(f1_score(y_test, predictions, zero_division=0)),
    )