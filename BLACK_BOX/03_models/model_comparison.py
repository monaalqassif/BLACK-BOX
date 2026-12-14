"""BLACK BOX - Part 3 (Bonus): Algorithm comparison.

Evaluates every trained model on the SAME test data, builds a comparison
table, and selects the best model.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (accuracy_score, f1_score, mean_absolute_error,
                             mean_squared_error, precision_score, r2_score,
                             recall_score)

CLASSIFICATION_METRICS = ["Accuracy", "Precision", "Recall", "F1"]
REGRESSION_METRICS = ["R2", "MAE", "MSE", "RMSE"]
LOWER_IS_BETTER = {"MAE", "MSE", "RMSE"}


def default_metric(task):
    """Main metric used to pick the best model."""
    return "Accuracy" if task == "classification" else "R2"


def evaluate_predictions(y_true, y_pred, task):
    """Return the metrics of one model as a dict."""
    if task == "classification":
        # 'weighted' works for both binary and multi-class problems.
        return {
            "Accuracy": accuracy_score(y_true, y_pred),
            "Precision": precision_score(y_true, y_pred, average="weighted",
                                         zero_division=0),
            "Recall": recall_score(y_true, y_pred, average="weighted",
                                   zero_division=0),
            "F1": f1_score(y_true, y_pred, average="weighted", zero_division=0),
        }
    mse = mean_squared_error(y_true, y_pred)
    return {
        "R2": r2_score(y_true, y_pred),
        "MAE": mean_absolute_error(y_true, y_pred),
        "MSE": mse,
        "RMSE": float(np.sqrt(mse)),
    }


def compare_models(trained_models, X_test, y_test, task, sort_by=None):
    """Predict with every model on the same test data and compare them.

    Returns a dict:
        comparison_table : DataFrame sorted best-first
        predictions      : {name: predictions on X_test}  (for Part 4)
        best_model_name  : name of the best algorithm
        best_model       : the fitted best model
        sort_by          : metric used to choose the best
        failed           : {name: error message}
    """
    task = str(task).lower()
    if task not in ("classification", "regression"):
        raise ValueError("task must be 'classification' or 'regression'.")
    if not trained_models:
        raise ValueError("No trained models were provided.")
    if X_test.shape[0] != len(y_test):
        raise ValueError("X_test and y_test have different numbers of rows.")

    metrics_list = (CLASSIFICATION_METRICS if task == "classification"
                    else REGRESSION_METRICS)
    sort_by = sort_by or default_metric(task)
    if sort_by not in metrics_list:
        raise ValueError(f"sort_by must be one of {metrics_list}.")

    rows, predictions, failed = [], {}, {}
    for name, model in trained_models.items():
        try:
            y_pred = model.predict(X_test)
            predictions[name] = y_pred
            rows.append({"Algorithm": name,
                         **evaluate_predictions(y_test, y_pred, task)})
        except Exception as exc:
            failed[name] = str(exc)

    if not rows:
        raise RuntimeError(f"No model could produce predictions: {failed}")

    table = pd.DataFrame(rows)
    ascending = sort_by in LOWER_IS_BETTER
    # Tie-break on F1 (classification) or R2 (regression).
    tie = "F1" if task == "classification" else "R2"
    table = table.sort_values(
        by=[sort_by, tie], ascending=[ascending, False]
    ).reset_index(drop=True)
    table.insert(0, "Rank", range(1, len(table) + 1))

    best_name = table.loc[0, "Algorithm"]
    return {
        "comparison_table": table,
        "predictions": predictions,
        "best_model_name": best_name,
        "best_model": trained_models[best_name],
        "sort_by": sort_by,
        "failed": failed,
        "task": task,
    }


def compare_from_prepared(trained_models, prepared, sort_by=None):
    """Shortcut: compare using the dictionary returned by Part 2."""
    return compare_models(trained_models, prepared["X_test_processed"],
                          prepared["y_test"], prepared["task"], sort_by)


def format_comparison(result, decimals=4):
    """Readable text version of the comparison, with the best model."""
    table = result["comparison_table"].round(decimals)
    return (f"MODEL COMPARISON (ranked by {result['sort_by']})\n"
            f"{table.to_string(index=False)}\n\n"
            f"Best model: {result['best_model_name']}")


def plot_model_comparison(result, metric=None, show=True):
    """Bar chart of one metric for all algorithms; best model highlighted."""
    metric = metric or result["sort_by"]
    table = result["comparison_table"]
    if metric not in table.columns:
        raise ValueError(f"Metric '{metric}' is not in the comparison table.")

    colors = ["#2e8b57" if n == result["best_model_name"] else "#6c8ebf"
              for n in table["Algorithm"]]
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.bar(table["Algorithm"], table[metric], color=colors)
    ax.bar_label(bars, labels=[f"{v:.3f}" for v in table[metric]], padding=3)
    ax.set_title(f"Algorithm Comparison - {metric}")
    ax.set_ylabel(metric)
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.tight_layout()
    if show:
        plt.show()
    return fig
