"""Load raw CSV files for the BLACK BOX project."""
from pathlib import Path
import pandas as pd


def load_csv(file_path, **read_csv_kwargs):
    """
    Read a CSV file and return its raw DataFrame.

    Parameters
    ----------
    file_path : str or file-like object
        Path to the CSV file, or an uploaded file object.
    **read_csv_kwargs
        Optional arguments passed to pandas.read_csv.

    Returns
    -------
    pandas.DataFrame
        The loaded raw dataset.
    """
    if file_path is None:
        raise ValueError("No CSV file was provided.")

    try:
        df = pd.read_csv(file_path, **read_csv_kwargs)
    except UnicodeDecodeError:
        # Common fallback for CSV files saved from Windows/Excel.
        if "encoding" in read_csv_kwargs:
            raise
        df = pd.read_csv(file_path, encoding="latin-1", **read_csv_kwargs)
    except pd.errors.EmptyDataError as exc:
        raise ValueError("The CSV file is empty.") from exc
    except Exception as exc:
        raise ValueError(f"Could not read the CSV file: {exc}") from exc

    if df.empty and len(df.columns) == 0:
        raise ValueError("The CSV file does not contain usable columns.")

    # Remove accidental spaces around column names, while preserving data.
    df.columns = [str(col).strip() for col in df.columns]
    return df


def load_uploaded_csv(uploaded_file):
    """Convenience wrapper for files uploaded through Google Colab."""
    return load_csv(uploaded_file)
