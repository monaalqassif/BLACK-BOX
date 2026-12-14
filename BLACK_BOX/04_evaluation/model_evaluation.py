
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    roc_curve,
    roc_auc_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_classification(model, X_test, y_test, model_name="Model", show=True):

    # Get predictions
    y_pred = model.predict(X_test)

    # Classification Report
    print(f"\n===== {model_name} =====")
    print(classification_report(y_test, y_pred, zero_division=0))
    report = classification_report(
        y_test, y_pred, output_dict=True, zero_division=0
    )

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(confusion_matrix=cm)
    display.plot(cmap="Blues")

    plt.title(f"{model_name} - Confusion Matrix")
    if show:
        plt.show()
    else:
        plt.close()

    return {
        "report": report,
        "confusion_matrix": cm,
        "predictions": y_pred
    }


def plot_roc_curve(model, X_test, y_test, model_name="Model", show=True):

    # Get prediction probabilities
    y_proba = model.predict_proba(X_test)

    # Binary classification
    if y_proba.shape[1] != 2:
        raise ValueError("This ROC function currently supports binary classification only.")

    positive_class = model.classes_[1]
    y_binary = (np.asarray(y_test) == positive_class).astype(int)

    fpr, tpr, thresholds = roc_curve(
        y_binary,
        y_proba[:, 1]
    )

    auc_score = roc_auc_score(y_binary, y_proba[:, 1])

    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, label=f"AUC = {auc_score:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--")

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{model_name} - ROC Curve")
    plt.legend()
    if show:
        plt.show()
    else:
        plt.close()

    return auc_score


def evaluate_regression(model, X_test, y_test, model_name="Model"):

    y_pred = model.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred)
    mse = mean_squared_error(y_test, y_pred)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, y_pred)

    print(f"\n===== {model_name} =====")
    print(f"MAE: {mae:.4f}")
    print(f"MSE: {mse:.4f}")
    print(f"RMSE: {rmse:.4f}")
    print(f"R2 Score: {r2:.4f}")

    return {
        "MAE": mae,
        "MSE": mse,
        "RMSE": rmse,
        "R2": r2,
        "predictions": y_pred
    }


# ===== Error analysis =====

def _finish_plot(show):
    if show:
        plt.show()
    else:
        plt.close()


def _table(y_test, y_pred):
    """Actual vs predicted values, keeping the original row index."""
    return pd.DataFrame(
        {"actual": np.asarray(y_test), "predicted": np.asarray(y_pred)},
        index=getattr(y_test, "index", None),
    )


def analyze_classification_errors(model, X_test, y_test, model_name="Model",
                                  top_n=5):
    table = _table(y_test, model.predict(X_test))
    errors = table[table["actual"] != table["predicted"]]

    summary = {
        "errors": errors,
        "error_count": len(errors),
        "error_rate": len(errors) / len(table),
        # how many times each actual class was predicted as another class
        "error_pairs": errors.value_counts(["actual", "predicted"]),
    }

    # False positives / negatives only make sense for two classes.
    # The positive class is model.classes_[1].
    if len(model.classes_) == 2:
        positive = model.classes_[1]
        summary["positive_class"] = positive
        summary["false_positives"] = int((errors["predicted"] == positive).sum())
        summary["false_negatives"] = int((errors["actual"] == positive).sum())

    print(f"\n===== Error Analysis: {model_name} =====")
    print(f"Wrong predictions: {len(errors)} of {len(table)} "
          f"({summary['error_rate']:.2%})")
    if "positive_class" in summary:
        print(f"Positive class: {summary['positive_class']} | "
              f"FP: {summary['false_positives']} | "
              f"FN: {summary['false_negatives']}")
    if len(errors):
        print(errors.head(top_n).to_string())

    return summary


def analyze_regression_errors(model, X_test, y_test, model_name="Model",
                              top_n=5, show=True):
    table = _table(y_test, model.predict(X_test))
    table["residual"] = table["actual"] - table["predicted"]
    table["absolute_error"] = table["residual"].abs()
    worst = table.sort_values("absolute_error", ascending=False).head(top_n)

    print(f"\n===== Error Analysis: {model_name} =====")
    print(f"Mean residual: {table['residual'].mean():.4f}")
    print("Largest errors:")
    print(worst.round(4).to_string())

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    left.scatter(table["predicted"], table["residual"], alpha=0.7)
    left.axhline(0, linestyle="--")
    left.set(xlabel="Predicted", ylabel="Residual",
             title=f"{model_name} - Residual Plot")
    right.hist(table["residual"], bins=20)
    right.set(xlabel="Residual", ylabel="Count", title="Error Distribution")
    fig.tight_layout()
    _finish_plot(show)

    return {
        "residuals": table,
        "worst_predictions": worst,
        "mean_residual": float(table["residual"].mean()),
        "std_residual": float(table["residual"].std()),
    }
