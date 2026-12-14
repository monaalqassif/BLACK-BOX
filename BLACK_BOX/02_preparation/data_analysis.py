"""BLACK BOX - Part 2: exploratory data analysis (EDA)."""
import pandas as pd
import matplotlib.pyplot as plt


def eda_summary(df):
    """Return useful descriptive information without changing the data."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    numerical = df.select_dtypes(include=["number"]).columns.tolist()
    categorical = [c for c in df.columns if c not in numerical]

    return {
        "shape": df.shape,
        "numerical_columns": numerical,
        "categorical_columns": categorical,
        "missing_values": df.isna().sum()[df.isna().sum() > 0].to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "numerical_summary": df[numerical].describe().round(2)
            if numerical else pd.DataFrame(),
        "categorical_summary": df[categorical].describe()
            if categorical else pd.DataFrame()
    }


def plot_histograms(df, columns=None):
    """Display histograms for numerical columns."""
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    if not cols:
        print("No numerical columns are available for histograms.")
        return
    df[cols].hist(figsize=(12, 8), bins=20)
    plt.suptitle("Numerical Features - Histograms")
    plt.tight_layout()
    plt.show()


def plot_boxplots(df, columns=None):
    """Display boxplots for numerical columns to inspect possible outliers."""
    cols = columns or df.select_dtypes(include=["number"]).columns.tolist()
    if not cols:
        print("No numerical columns are available for boxplots.")
        return
    for col in cols:
        plt.figure(figsize=(7, 3))
        plt.boxplot(df[col].dropna())
        plt.title(f"Boxplot: {col}")
        plt.ylabel(col)
        plt.tight_layout()
        plt.show()


def plot_correlation_heatmap(df):
    """Display a correlation matrix for numerical columns."""
    numerical = df.select_dtypes(include=["number"])
    if numerical.shape[1] < 2:
        print("At least two numerical columns are needed for correlation.")
        return
    corr = numerical.corr()
    fig, ax = plt.subplots(figsize=(9, 6))
    image = ax.imshow(corr, aspect="auto")
    ax.set_xticks(range(len(corr.columns)))
    ax.set_yticks(range(len(corr.columns)))
    ax.set_xticklabels(corr.columns, rotation=45, ha="right")
    ax.set_yticklabels(corr.columns)
    fig.colorbar(image, ax=ax, label="Correlation")
    ax.set_title("Correlation Heatmap")
    fig.tight_layout()
    plt.show()
