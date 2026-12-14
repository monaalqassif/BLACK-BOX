# BLACK BOX

### Advanced Machine Learning Studio

**BLACK BOX** is an end-to-end, interactive machine learning platform
that streamlines the complete model development workflow---from
exploratory data analysis and data quality assessment to preprocessing,
model training, evaluation, explainability, and deployment-ready
exports.

The project combines an automated machine learning pipeline with a
responsive **Streamlit** interface, making it easier to inspect
datasets, compare algorithms, understand model behavior, and export
results.

------------------------------------------------------------------------

## Table of Contents

-   [Key Features](#key-features)
-   [Project Structure](#project-structure)
-   [Installation](#installation)
-   [Usage](#usage)
    -   [Run the Full Pipeline](#1-run-the-full-pipeline-cli)
    -   [Run the Test Suite](#2-run-the-test-suite)
    -   [Launch the Web Interface](#3-launch-the-web-interface)
-   [Supported Models](#supported-models)
-   [Outputs](#outputs)

------------------------------------------------------------------------

## Key Features

### 1. Data Quality Assessment

-   Detects missing values and duplicate records.
-   Identifies constant columns.
-   Detects potential outliers using the Interquartile Range (IQR)
    method.
-   Generates a structured data quality report.

### 2. Automatic Problem Detection

-   Detects whether a machine learning task is a **classification** or
    **regression** problem.
-   Uses target-column characteristics to help determine the appropriate
    workflow.

### 3. Automated Data Preprocessing

-   Handles missing values through suitable imputation strategies.
-   Scales numerical features.
-   Encodes categorical features.
-   Uses robust, reusable Scikit-learn preprocessing pipelines.

### 4. Model Training and Comparison

-   Trains multiple machine learning algorithms.
-   Evaluates models using a consistent train/test split.
-   Compares model performance to support model selection.

### 5. Model Evaluation and Error Analysis

For classification tasks: - Classification reports. - Confusion
matrices. - ROC-AUC analysis and curves, where applicable.

For regression tasks: - Residual analysis. - Absolute error
diagnostics. - Regression performance metrics.

### 6. Model Explainability (XAI)

-   Uses SHAP (SHapley Additive exPlanations) for global and local
    explanations.
-   Supports permutation feature importance.
-   Helps identify which features influence model predictions.

### 7. Automated Testing

-   Includes an integrated test suite for pipeline verification.
-   Tests end-to-end behavior on classification and regression datasets.

### 8. Interactive Streamlit Interface

-   Responsive web-based interface.
-   Dark and light theme support.
-   Custom interactive robot interface.
-   Accessible tools for exploring data and reviewing model results.

### 9. Export and Reporting

-   Generates comprehensive reports.
-   Exports cleaned datasets.
-   Saves trained models using Joblib for later use.

------------------------------------------------------------------------

## Project Structure

``` text
BLACK_BOX/
│
├── 01_data_quality/
│   ├── data_loader.py
│   ├── data_inspection.py
│   └── data_quality_report.py
│
├── 02_preparation/
│   ├── data_analysis.py
│   ├── data_splitting.py
│   └── preprocessing.py
│
├── 03_models/
│   ├── model_comparison.py
│   └── model_training.py
│
├── 04_evaluation/
│   ├── model_evaluation.py
│   ├── model_explainability.py
│   ├── error_analysis.py
│   └── test_part4.py
│
├── 05_gui_E/
│   ├── app.py
│   ├── robot.html
│   └── style.css
│
├── sample_data/
│   ├── sample_dataset.csv
│   └── diabetes_regression.csv
│
├── models/
│
├── requirements.txt
├── run_pipeline.py
└── README.md
```

------------------------------------------------------------------------

## Installation

### Requirements

-   Python **3.8 or higher**
-   pip
-   The dependencies listed in `requirements.txt`

### Setup

1.  Clone the repository:

    ``` bash
    git clone <repository-url>
    ```

2.  Navigate to the project directory:

    ``` bash
    cd BLACK_BOX
    ```

3.  Install the required dependencies:

    ``` bash
    pip install -r requirements.txt
    ```

------------------------------------------------------------------------

## Usage

### 1. Run the Full Pipeline (CLI)

Run the complete machine learning pipeline by providing a dataset path
and its target column:

``` bash
python run_pipeline.py path/to/dataset.csv target_column_name
```

Replace: - `path/to/dataset.csv` with the path to your CSV file. -
`target_column_name` with the name of the column you want to predict.

### 2. Run the Test Suite

Execute the automated tests for pipeline and model evaluation:

``` bash
python 04_evaluation/test_part4.py
```

### 3. Launch the Web Interface

Launch the interactive Streamlit application through the main pipeline
script:

``` bash
python run_pipeline.py --gui
```

Alternatively, start Streamlit directly:

``` bash
streamlit run 05_gui_E/app.py
```

------------------------------------------------------------------------

## Supported Models

The platform includes the following algorithms:

  -----------------------------------------------------------------------
  Algorithm                           Typical task
  ----------------------------------- -----------------------------------
  Logistic Regression                 Classification

  Decision Tree                       Classification and regression,
                                      depending on implementation

  Random Forest                       Classification and regression,
                                      depending on implementation

  K-Nearest Neighbors (KNN)           Classification and regression,
                                      depending on implementation

  Linear Regression                   Regression
  -----------------------------------------------------------------------

------------------------------------------------------------------------

## Outputs

Depending on the selected workflow, BLACK BOX can produce:

-   Data quality and inspection reports.
-   Analysis of the dataset and preprocessing results.
-   Comparative model evaluation results.
-   Classification and regression diagnostics.
-   Feature-importance and explainability outputs.
-   Cleaned dataset exports.
-   Serialized trained models saved with Joblib.

------------------------------------------------------------------------

## Technologies

-   **Python** --- Core programming language
-   **Pandas & NumPy** --- Data manipulation and numerical computing
-   **Scikit-learn** --- Preprocessing, model training, and evaluation
-   **SHAP** --- Model explainability
-   **Streamlit** --- Interactive web interface
-   **Joblib** --- Model serialization

------------------------------------------------------------------------

*BLACK BOX --- Explore your data. Train your models. Understand your
results.*
