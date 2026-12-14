import os
import sys
import subprocess
from pathlib import Path

import joblib

ROOT = Path(__file__).resolve().parent

MODULE_FOLDERS = [
    "01_data_quality",
    "02_preparation",
    "03_models",
    "04_evaluation",
]

for folder in MODULE_FOLDERS:
    folder_path = str(ROOT / folder)
    if folder_path not in sys.path:
        sys.path.insert(0, folder_path)


def resolve_path(path):
    path = Path(path)

    if path.is_absolute():
        return path

    return ROOT / path


def find_gui_app():
    for folder in sorted(ROOT.iterdir()):
        if folder.is_dir() and folder.name.startswith("05_gui"):
            app_path = folder / "app.py"

            if app_path.is_file():
                return app_path

    return None


def run_all(path, target="target", show_plots=False):
    from data_loader import load_csv
    from data_inspection import inspect_data
    from data_quality_report import (
        generate_quality_report,
        format_quality_report
    )
    from data_splitting import prepare_dataset
    from model_training import train_from_prepared, save_models
    from model_comparison import (
        compare_from_prepared,
        format_comparison
    )
    import model_evaluation as evaluation_module

    try:
        from model_explainability import explain_model
    except ImportError:
        explain_model = None

    dataset_path = resolve_path(path)

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Dataset file was not found: {dataset_path}"
        )

    df = load_csv(dataset_path)

    inspection = inspect_data(df)
    quality_report = generate_quality_report(df, inspection)

    print(format_quality_report(quality_report))

    prepared = prepare_dataset(
        df,
        target_column=target,
        task="auto"
    )

    training = train_from_prepared(prepared)

    models_folder = ROOT / "models"
    models_folder.mkdir(parents=True, exist_ok=True)

    saved_models = save_models(
        training["models"],
        folder=models_folder
    )

    preprocessor_path = models_folder / "preprocessor.joblib"
    joblib.dump(prepared["preprocessor"], preprocessor_path)

    metadata = {
        "target": target,
        "task": prepared["task"],
        "feature_names": prepared["feature_names"],
        "model_names": list(training["models"].keys()),
        "preprocessor": str(preprocessor_path)
    }

    joblib.dump(metadata, models_folder / "metadata.joblib")

    comparison = compare_from_prepared(
        training["models"],
        prepared
    )

    evaluation_results = {}
    shap_results = {}

    for name, model in training["models"].items():

        if prepared["task"] == "classification":

            evaluation_result = (
                evaluation_module.evaluate_classification(
                    model,
                    prepared["X_test_processed"],
                    prepared["y_test"],
                    model_name=name,
                    show=show_plots
                )
            )

            error_result = (
                evaluation_module.analyze_classification_errors(
                    model,
                    prepared["X_test_processed"],
                    prepared["y_test"],
                    model_name=name
                )
            )

            if hasattr(model, "predict_proba"):
                try:
                    auc_score = evaluation_module.plot_roc_curve(
                        model,
                        prepared["X_test_processed"],
                        prepared["y_test"],
                        model_name=name,
                        show=show_plots
                    )
                    evaluation_result["ROC_AUC"] = auc_score
                except ValueError:
                    evaluation_result["ROC_AUC"] = None

        else:

            evaluation_result = (
                evaluation_module.evaluate_regression(
                    model,
                    prepared["X_test_processed"],
                    prepared["y_test"],
                    model_name=name
                )
            )

            error_result = (
                evaluation_module.analyze_regression_errors(
                    model,
                    prepared["X_test_processed"],
                    prepared["y_test"],
                    model_name=name,
                    show=show_plots
                )
            )

        evaluation_result["error_analysis"] = error_result
        evaluation_results[name] = evaluation_result

        if explain_model is not None:
            shap_results[name] = explain_model(
                model,
                prepared["X_train_processed"],
                prepared["X_test_processed"],
                prepared["feature_names"],
                model_name=name,
                task=prepared["task"],
                show=show_plots
            )
        else:
            shap_results[name] = None

    print("\n" + format_comparison(comparison))

    print("\nSaved models:")
    for name, saved_path in saved_models.items():
        print(f"{name}: {saved_path}")

    print(f"Preprocessor: {preprocessor_path}")

    return (
        prepared,
        training,
        comparison,
        evaluation_results,
        shap_results
    )


def run(path, target="target", show_plots=False):
    return run_all(
        path=path,
        target=target,
        show_plots=show_plots
    )


if __name__ == "__main__":

    if len(sys.argv) == 1 or "--gui" in sys.argv:
        app_path = find_gui_app()

        if app_path is None:
            sys.exit("GUI application was not found in a 05_gui folder.")

        command = [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(app_path)
        ]

        sys.exit(subprocess.call(command))

    dataset_path = sys.argv[1]
    target_column = (
        sys.argv[2] if len(sys.argv) > 2 else "target"
    )

    run(
        path=dataset_path,
        target=target_column,
        show_plots=False
    )