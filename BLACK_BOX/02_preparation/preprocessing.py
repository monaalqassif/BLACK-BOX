import pandas as pd


def basic_cleaning(
    df,
    target_column=None,
    remove_duplicates=True,
    drop_empty_columns=True,
    drop_constant_columns=True
):

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    if df.empty:
        raise ValueError("The dataset is empty.")

    if target_column is not None and target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' was not found."
        )

    cleaned = df.copy()

    log = {
        "rows_before": len(cleaned),
        "columns_before": len(cleaned.columns),
        "duplicates_removed": 0,
        "empty_columns_removed": [],
        "constant_columns_removed": [],
        "rows_after": 0,
        "columns_after": 0
    }

    if remove_duplicates:

        previous_rows = len(cleaned)

        cleaned = cleaned.drop_duplicates().copy()

        log["duplicates_removed"] = (
            previous_rows - len(cleaned)
        )

    feature_columns = [
        column
        for column in cleaned.columns
        if column != target_column
    ]

    if drop_empty_columns:

        empty_columns = [
            column
            for column in feature_columns
            if cleaned[column].isna().all()
        ]

        cleaned = cleaned.drop(
            columns=empty_columns
        )

        log["empty_columns_removed"] = empty_columns

    if drop_constant_columns:

        feature_columns = [
            column
            for column in cleaned.columns
            if column != target_column
        ]

        constant_columns = [
            column
            for column in feature_columns
            if cleaned[column].nunique(dropna=True) <= 1
        ]

        cleaned = cleaned.drop(
            columns=constant_columns
        )

        log["constant_columns_removed"] = constant_columns

    if target_column is not None and target_column not in cleaned.columns:
        raise ValueError(
            "The target column was removed during cleaning."
        )

    if cleaned.shape[1] == 0:
        raise ValueError(
            "No columns remain after cleaning."
        )

    log["rows_after"] = len(cleaned)
    log["columns_after"] = len(cleaned.columns)

    return cleaned, log


def get_column_groups(X):

    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame.")

    numerical_columns = (
        X.select_dtypes(include=["number"]).columns.tolist()
    )

    categorical_columns = [
        column
        for column in X.columns
        if column not in numerical_columns
    ]

    return numerical_columns, categorical_columns