"""BLACK BOX - Part 3: Model Training (multiple algorithms).

Receives the output of Part 2 (prepare_dataset) and trains several
algorithms on the SAME training split, then saves the trained models.

Classification : Logistic Regression, Decision Tree, Random Forest, KNN
Regression     : Linear Regression, Decision Tree, Random Forest, KNN
"""
import json
import time
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

VALID_TASKS = ("classification", "regression")


def _check_task(task):
    task = str(task).lower()
    if task not in VALID_TASKS:
        raise ValueError("task must be 'classification' or 'regression'.")
    return task


def get_models(task, random_state=42, params=None, n_train=None):
    """Return {algorithm name: untrained model} for the given task.

    params : optional dict to tune any algorithm, e.g.
             {"Random Forest": {"n_estimators": 300, "max_depth": 10}}
             Values given here override the defaults below.
    n_train: number of training rows; used to keep KNN's k valid on small data.
    """
    task = _check_task(task)
    params = params or {}

    k = 5
    if n_train is not None:
        k = max(1, min(k, int(n_train)))

    if task == "classification":
        defaults = {
            "Logistic Regression": (LogisticRegression,
                                    {"max_iter": 1000, "random_state": random_state}),
            "Decision Tree": (DecisionTreeClassifier,
                              {"random_state": random_state}),
            "Random Forest": (RandomForestClassifier,
                              {"n_estimators": 100, "random_state": random_state,
                               "n_jobs": -1}),
            "KNN": (KNeighborsClassifier, {"n_neighbors": k}),
        }
    else:
        defaults = {
            "Linear Regression": (LinearRegression, {}),
            "Decision Tree": (DecisionTreeRegressor,
                              {"random_state": random_state}),
            "Random Forest": (RandomForestRegressor,
                              {"n_estimators": 100, "random_state": random_state,
                               "n_jobs": -1}),
            "KNN": (KNeighborsRegressor, {"n_neighbors": k}),
        }

    unknown = set(params) - set(defaults)
    if unknown:
        raise ValueError(
            f"Unknown algorithm name(s) in params: {sorted(unknown)}. "
            f"Available: {list(defaults)}")

    models = {}
    for name, (cls, base) in defaults.items():
        kwargs = {**base, **params.get(name, {})}
        models[name] = cls(**kwargs)
    return models


def train_model(model, X_train, y_train):
    """Fit one model and return (fitted model, training seconds)."""
    start = time.perf_counter()
    model.fit(X_train, y_train)
    return model, time.perf_counter() - start


def train_all_models(X_train, y_train, task, params=None, random_state=42):
    """Train every algorithm on the same training data.

    Returns a dict:
        models   : {name: fitted model}
        summary  : DataFrame (algorithm, status, training_time_sec)
        failed   : {name: error message}  (one failing model never stops others)
        task     : the task used
    """
    task = _check_task(task)
    if X_train is None or y_train is None:
        raise ValueError("X_train and y_train are required.")
    if X_train.shape[0] != len(y_train):
        raise ValueError("X_train and y_train have different numbers of rows.")
    if X_train.shape[0] < 2:
        raise ValueError("Not enough training rows to train models.")
    if task == "classification" and pd.Series(y_train).nunique() < 2:
        raise ValueError("Classification needs at least 2 classes in y_train.")

    candidates = get_models(task, random_state, params, X_train.shape[0])

    trained, failed, rows = {}, {}, []
    for name, model in candidates.items():
        try:
            fitted, seconds = train_model(model, X_train, y_train)
            trained[name] = fitted
            rows.append({"Algorithm": name, "Status": "Trained",
                         "Training Time (s)": round(seconds, 4)})
        except Exception as exc:  # keep going with the other algorithms
            failed[name] = str(exc)
            rows.append({"Algorithm": name, "Status": f"Failed: {exc}",
                         "Training Time (s)": None})

    if not trained:
        raise RuntimeError(f"All models failed to train: {failed}")

    return {"models": trained, "summary": pd.DataFrame(rows),
            "failed": failed, "task": task}


def train_from_prepared(prepared, params=None, random_state=42):
    """Shortcut: train using the dictionary returned by Part 2 prepare_dataset."""
    return train_all_models(
        prepared["X_train_processed"], prepared["y_train"],
        prepared["task"], params=params, random_state=random_state)


def _safe_filename(name):
    return name.lower().replace(" ", "_") + ".joblib"


def save_models(trained_models, folder="models"):
    """Save each trained model to <folder>/<name>.joblib; return the paths.

    A small manifest.json keeps the original algorithm names (e.g. "KNN").
    """
    Path(folder).mkdir(parents=True, exist_ok=True)
    paths, manifest = {}, {}
    for name, model in trained_models.items():
        path = Path(folder) / _safe_filename(name)
        joblib.dump(model, path)
        paths[name] = str(path)
        manifest[path.name] = name
    with open(Path(folder) / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return paths


def load_models(folder="models"):
    """Load every saved model in the folder back into {name: model}."""
    folder = Path(folder)
    if not folder.is_dir():
        raise FileNotFoundError(f"Models folder '{folder}' was not found.")
    names = {}
    manifest_path = folder / "manifest.json"
    if manifest_path.exists():
        with open(manifest_path, encoding="utf-8") as f:
            names = json.load(f)
    # With a manifest, load only the models listed in it (so other files such
    # as preprocessor.joblib are never mistaken for models).
    files = ([folder / n for n in sorted(names) if (folder / n).exists()]
             if names else sorted(folder.glob("*.joblib")))
    if not files:
        raise FileNotFoundError(f"No saved models found in '{folder}'.")
    return {names.get(f.name, f.stem.replace("_", " ").title()): joblib.load(f)
            for f in files}
