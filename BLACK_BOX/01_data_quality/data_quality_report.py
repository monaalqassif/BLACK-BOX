"""Build a readable Data Quality Report for BLACK BOX."""
import pandas as pd


def generate_quality_report(df, inspection):
    """
    Return a report dictionary and a printable text report.

    This function only reports problems; it does not clean or alter df.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("df must be a pandas DataFrame.")

    outlier_total = sum(
        item["count"] for item in inspection["outliers"].values()
    )
    constant_count = len(inspection["constant_columns"])
    all_missing_count = len(inspection["all_missing_columns"])
    missing_total = inspection["missing_total"]
    duplicate_total = inspection["duplicate_rows"]

    issues = []
    if missing_total:
        issues.append(f"{missing_total} missing value(s)")
    if duplicate_total:
        issues.append(f"{duplicate_total} duplicated row(s)")
    if outlier_total:
        issues.append(f"{outlier_total} potential outlier value(s)")
    if constant_count:
        issues.append(f"{constant_count} constant column(s)")
    if all_missing_count:
        issues.append(f"{all_missing_count} completely empty column(s)")

    if not issues:
        status = "Good"
        summary = "No common data-quality issues were detected."
    elif missing_total or duplicate_total or all_missing_count:
        status = "Needs attention"
        summary = "The dataset contains issues that should be reviewed before ML."
    else:
        status = "Review recommended"
        summary = "Potential outliers or constant columns were detected."

    report = {
        "status": status,
        "summary": summary,
        "rows": inspection["shape"]["rows"],
        "columns": inspection["shape"]["columns"],
        "numerical_columns": inspection["column_types"]["numerical"],
        "categorical_columns": inspection["column_types"]["categorical"],
        "missing_values_by_column": inspection["missing_values"],
        "missing_total": missing_total,
        "duplicate_rows": duplicate_total,
        "outliers_by_column": inspection["outliers"],
        "outlier_total": int(outlier_total),
        "constant_columns": inspection["constant_columns"],
        "all_missing_columns": inspection["all_missing_columns"],
        "issues": issues
    }
    return report


def format_quality_report(report):
    """Convert the report dictionary into a readable text report."""
    lines = [
        "=" * 55,
        "BLACK BOX - DATA QUALITY REPORT",
        "=" * 55,
        f"Status: {report['status']}",
        report["summary"],
        "",
        f"Dataset size: {report['rows']} rows x {report['columns']} columns",
        f"Numerical columns ({len(report['numerical_columns'])}): "
        f"{', '.join(map(str, report['numerical_columns'])) or 'None'}",
        f"Categorical columns ({len(report['categorical_columns'])}): "
        f"{', '.join(map(str, report['categorical_columns'])) or 'None'}",
        "",
        f"Total missing values: {report['missing_total']}",
    ]

    if report["missing_values_by_column"]:
        lines.append("Missing values by column:")
        for col, count in report["missing_values_by_column"].items():
            lines.append(f"  - {col}: {count}")
    else:
        lines.append("Missing values by column: None")

    lines.extend([
        f"Duplicate rows: {report['duplicate_rows']}",
        f"Potential outlier values: {report['outlier_total']}"
    ])

    for col, details in report["outliers_by_column"].items():
        if details["count"] > 0:
            lines.append(f"  - {col}: {details['count']}")

    lines.extend([
        "Constant columns: "
        + (", ".join(map(str, report["constant_columns"])) or "None"),
        "Completely empty columns: "
        + (", ".join(map(str, report["all_missing_columns"])) or "None"),
        "",
        "Detected issues:"
    ])
    lines.extend([f"  - {issue}" for issue in report["issues"]]
                 or ["  - No issues detected."])
    lines.append("=" * 55)
    return "\n".join(lines)


def save_quality_report(report, output_path="data_quality_report.txt"):
    """Save the formatted report as a UTF-8 text file."""
    with open(output_path, "w", encoding="utf-8") as file:
        file.write(format_quality_report(report))
    return output_path
