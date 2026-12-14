
import numpy as np
import shap
import matplotlib.pyplot as plt


def explain_model(
    model,
    X_train,
    X_test,
    feature_names,
    model_name="Model",
    task="classification",
    max_samples=100,
    show=True
):
    """
    Explain a trained ML model using SHAP.

    X_train and X_test must be the processed datasets.
    """

    # Convert sparse matrices to dense arrays if needed
    if hasattr(X_train, "toarray"):
        X_train = X_train.toarray()

    if hasattr(X_test, "toarray"):
        X_test = X_test.toarray()

    X_train = np.asarray(X_train)
    X_test = np.asarray(X_test)

    # Limit background and test samples for faster explanation
    background = shap.sample(
        X_train,
        min(max_samples, len(X_train)),
        random_state=42
    )

    samples = X_test[:min(max_samples, len(X_test))]

    print(f"\n===== SHAP Explanation: {model_name} =====")

    try:
        # Tree-based models
        if hasattr(model, "tree_") or hasattr(model, "estimators_"):
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(samples)

        # Linear models
        elif hasattr(model, "coef_"):
            explainer = shap.LinearExplainer(model, background)
            shap_values = explainer.shap_values(samples)

        # Other models such as KNN
        else:
            predict_function = (
                model.predict_proba
                if task == "classification"
                and hasattr(model, "predict_proba")
                else model.predict
            )

            explainer = shap.KernelExplainer(
                predict_function,
                background
            )

            shap_values = explainer.shap_values(
                samples,
                nsamples=100
            )

        # Handle SHAP output for multiple classes
        values = shap_values

        if isinstance(values, list):
            values = values[-1]

        if isinstance(values, np.ndarray) and values.ndim == 3:
            values = values[:, :, -1]

        # Global feature importance
        shap.summary_plot(
            values,
            samples,
            feature_names=feature_names,
            show=False
        )

        plt.title(f"{model_name} - SHAP Summary")
        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.close()

        # Feature importance bar chart
        shap.summary_plot(
            values,
            samples,
            feature_names=feature_names,
            plot_type="bar",
            show=False
        )

        plt.title(f"{model_name} - Feature Importance")
        plt.tight_layout()
        if show:
            plt.show()
        else:
            plt.close()

        return {
            "explainer": explainer,
            "shap_values": shap_values,
            "feature_names": feature_names
        }

    except Exception as error:
        print(f"SHAP explanation failed for {model_name}: {error}")
        return None
