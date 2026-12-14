"""Inspect a dataset and detect common data-quality problems."""
import pandas as pd


def _column_types(df):
    numerical = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = [
        col for col in df.columns
        if col not in numerical
    ]
    return {"numerical": numerical, "categorical": categorical}


def _detect_outliers_iqr(df):
    """
    Detect numerical outliers using the IQR rule.

    An outlier is a value below Q1 - 1.5*IQR or above Q3 + 1.5*IQR.
    Columns with fewer than 4 valid values or IQR=0 are skipped.
    """
    results = {}
    for col in df.select_dtypes(include=["number"]).columns:
        values = df[col].dropna()
        if len(values) < 4:
            results[col] = {
                "count": 0, "lower_bound": None, "upper_bound": None,
                "note": "Skipped: fewer than 4 non-missing values."
            }
            continue

        q1 = values.quantile(0.25)
        q3 = values.quantile(0.75)
        iqr = q3 - q1

        if pd.isna(iqr) or iqr == 0:
            results[col] = {
                "count": 0, "lower_bound": float(q1) if pd.notna(q1) else None,
                "upper_bound": float(q3) if pd.notna(q3) else None,
                "note": "Skipped: IQR is zero or unavailable."
            }
            continue

        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((values < lower) | (values > upper)).sum())

        results[col] = {
            "count": count,
            "lower_bound": float(lower),
            "upper_bound": float(upper),
            "note": None
        }
    return results


def inspect_data(df):
    """
    Analyze a DataFrame without modifying or cleaning it.

    Returns a dictionary designed to be passed to
    data_quality_report.generate_quality_report().
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")
    if df.columns.empty:
        raise ValueError("The dataset has no columns.")

    types = _column_types(df)
    missing = df.isna().sum()
    duplicate_count = int(df.duplicated().sum())

    constant_columns = []
    all_missing_columns = []
    for col in df.columns:
        unique_count = int(df[col].nunique(dropna=True))
        if df[col].isna().all():
            all_missing_columns.append(col)
        elif unique_count <= 1:
            constant_columns.append(col)

    return {
        "shape": {"rows": int(df.shape[0]), "columns": int(df.shape[1])},
        "preview": df.head(5),
        "column_types": types,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {
            col: int(count) for col, count in missing.items() if count > 0
        },
        "missing_total": int(missing.sum()),
        "duplicate_rows": duplicate_count,
        "outliers": _detect_outliers_iqr(df),
        "constant_columns": constant_columns,
        "all_missing_columns": all_missing_columns,
        "unique_values": {
            col: int(df[col].nunique(dropna=True)) for col in df.columns
        }
    }
