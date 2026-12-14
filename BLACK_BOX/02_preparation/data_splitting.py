import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from preprocessing import basic_cleaning, get_column_groups


VALID_TASKS = ("classification", "regression")
VALID_NUMERIC_STRATEGIES = ("mean", "median")
VALID_CATEGORICAL_STRATEGIES = ("most_frequent", "constant")


def detect_problem_type(target):

    if not isinstance(target, pd.Series):
        target = pd.Series(target)

    if not pd.api.types.is_numeric_dtype(target):
        return "classification"

    unique_count = target.nunique(dropna=True)

    if unique_count <= 20:
        return "classification"

    return "regression"


def build_preprocessor(
    X,
    scale_numeric=True,
    numeric_strategy="median",
    categorical_strategy="most_frequent"
):

    if numeric_strategy not in VALID_NUMERIC_STRATEGIES:
        raise ValueError(
            "numeric_strategy must be 'mean' or 'median'."
        )

    if categorical_strategy not in VALID_CATEGORICAL_STRATEGIES:
        raise ValueError(
            "categorical_strategy must be "
            "'most_frequent' or 'constant'."
        )

    numerical_columns, categorical_columns = get_column_groups(X)

    transformers = []

    if numerical_columns:

        numeric_steps = [
            (
                "imputer",
                SimpleImputer(
                    strategy=numeric_strategy,
                    keep_empty_features=True
                )
            )
        ]

        if scale_numeric:
            numeric_steps.append(
                ("scaler", StandardScaler())
            )

        numeric_pipeline = Pipeline(numeric_steps)

        transformers.append(
            (
                "numeric",
                numeric_pipeline,
                numerical_columns
            )
        )

    if categorical_columns:

        if categorical_strategy == "constant":

            categorical_imputer = SimpleImputer(
                strategy="constant",
                fill_value="Missing",
                keep_empty_features=True
            )

        else:

            categorical_imputer = SimpleImputer(
                strategy="most_frequent",
                keep_empty_features=True
            )

        categorical_pipeline = Pipeline([
            ("imputer", categorical_imputer),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append(
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        )

    if not transformers:
        raise ValueError(
            "No usable feature columns remain after cleaning."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def prepare_dataset(
    df,
    target_column,
    task="auto",
    test_size=0.2,
    random_state=42,
    scale_numeric=True,
    numeric_strategy="median",
    categorical_strategy="most_frequent"
):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found."
        )

    if not 0 < test_size < 1:
        raise ValueError(
            "test_size must be between 0 and 1."
        )

    cleaned, cleaning_log = basic_cleaning(
        df,
        target_column=target_column
    )

    rows_before_target_drop = len(cleaned)

    cleaned = cleaned.dropna(
        subset=[target_column]
    ).copy()

    cleaning_log["rows_without_target_removed"] = (
        rows_before_target_drop - len(cleaned)
    )

    if len(cleaned) < 2:
        raise ValueError(
            "Not enough rows remain after removing missing targets."
        )

    y = cleaned[target_column]

    X = cleaned.drop(
        columns=[target_column]
    ).copy()

    X = X.replace(
        [float("inf"), float("-inf")],
        float("nan")
    )

    boolean_columns = X.select_dtypes(
        include=["bool"]
    ).columns

    for column in boolean_columns:
        X[column] = X[column].astype(str)

    if X.shape[1] == 0:
        raise ValueError(
            "No feature columns remain after cleaning."
        )

    if task == "auto":
        detected_task = detect_problem_type(y)
    else:
        detected_task = str(task).lower()

    if detected_task not in VALID_TASKS:
        raise ValueError(
            "task must be 'auto', 'classification', or 'regression'."
        )

    stratify_values = None

    if detected_task == "classification":

        class_counts = y.value_counts(dropna=False)

        if len(class_counts) > 1 and class_counts.min() >= 2:
            stratify_values = y

    try:

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_values
        )

    except ValueError as error:

        raise ValueError(
            "The dataset could not be split. Check the number of rows, "
            "test size, and class distribution."
        ) from error

    if detected_task == "classification" and y_train.nunique() < 2:
        raise ValueError(
            "The training data contains only one class. "
            "Use more data or change the test size."
        )

    preprocessor = build_preprocessor(
        X_train,
        scale_numeric=scale_numeric,
        numeric_strategy=numeric_strategy,
        categorical_strategy=categorical_strategy
    )

    X_train_processed = preprocessor.fit_transform(X_train)

    X_test_processed = preprocessor.transform(X_test)

    try:

        feature_names = (
            preprocessor
            .get_feature_names_out()
            .tolist()
        )

    except Exception:

        feature_names = [
            f"feature_{index}"
            for index in range(X_train_processed.shape[1])
        ]

    return {
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
        "X_train_processed": X_train_processed,
        "X_test_processed": X_test_processed,
        "preprocessor": preprocessor,
        "feature_names": feature_names,
        "task": detected_task,
        "cleaning_log": cleaning_log,
        "numeric_strategy": numeric_strategy,
        "categorical_strategy": categorical_strategy
    }