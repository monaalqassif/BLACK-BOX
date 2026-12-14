from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_pipeline import run


def check_dataset(dataset_path, expected_task):

    if not dataset_path.is_file():
        raise FileNotFoundError(
            f"Test dataset was not found: {dataset_path}"
        )

    prepared, training, comparison, evaluation, shap_results = run(
        path=dataset_path,
        target="target",
        show_plots=False
    )

    assert prepared["task"] == expected_task

    test_rows = len(prepared["y_test"])

    assert len(training["models"]) > 0
    assert not comparison["comparison_table"].empty

    for model_name in training["models"]:

        assert model_name in evaluation

        assert model_name in shap_results
        assert shap_results[model_name] is not None, (
            f"SHAP explanation failed for {model_name}"
        )

        error_analysis = evaluation[model_name]["error_analysis"]

        if expected_task == "classification":

            assert "accuracy" in evaluation[model_name]["report"]

            assert (
                error_analysis["error_count"]
                == len(error_analysis["errors"])
            )

            assert error_analysis["error_count"] <= test_rows

            if len(prepared["y_test"].unique()) == 2:

                assert (
                    error_analysis["false_positives"]
                    + error_analysis["false_negatives"]
                    == error_analysis["error_count"]
                )

        else:

            assert evaluation[model_name]["RMSE"] >= 0

            assert (
                len(error_analysis["residuals"])
                == test_rows
            )

    print(f"\n{expected_task.upper()} TEST PASSED")
    print(f"Dataset: {dataset_path.name}")
    print(f"Test rows: {test_rows}")
    print(f"Models tested: {len(training['models'])}")


if __name__ == "__main__":

    sample_classification = (
        ROOT / "sample_data" / "sample_dataset.csv"
    )

    sample_regression = (
        ROOT / "sample_data" / "diabetes_regression.csv"
    )

    check_dataset(
        sample_classification,
        "classification"
    )

    check_dataset(
        sample_regression,
        "regression"
    )

    print("\nALL CHECKS PASSED")