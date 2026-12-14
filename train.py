"""Train, evaluate, plot, and compare scratch linear regression with sklearn."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split

from linear_regression import LinearRegressionScratch


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
DATA_DIR.mkdir(exist_ok=True)
OUTPUT_DIR.mkdir(exist_ok=True)


def manual_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Calculate test MSE and R² manually, without sklearn metrics."""
    y_true = np.asarray(y_true, dtype=float).reshape(-1)
    y_pred = np.asarray(y_pred, dtype=float).reshape(-1)
    mse = np.mean((y_true - y_pred) ** 2)
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_total = np.sum((y_true - np.mean(y_true)) ** 2)
    r2 = 1.0 - (ss_res / ss_total)
    return {"mse": float(mse), "r2": float(r2)}


def load_dataset():
    """Load the real California Housing dataset and cache a CSV copy."""
    csv_path = DATA_DIR / "california_housing.csv"
    if csv_path.exists():
        frame = pd.read_csv(csv_path)
        target = "MedHouseVal"
        if target not in frame.columns:
            raise ValueError(f"{csv_path} must contain a '{target}' column.")
        frame = frame.dropna()
        X = frame.drop(columns=[target]).to_numpy(dtype=float)
        y = frame[target].to_numpy(dtype=float)
        feature_names = list(frame.drop(columns=[target]).columns)
        return X, y, feature_names

    print("Downloading California Housing dataset (first run only)...")
    dataset = fetch_california_housing(as_frame=True)
    frame = dataset.frame.rename(columns={"MedHouseVal": "MedHouseVal"})
    frame.to_csv(csv_path, index=False)
    frame = frame.dropna()
    X = frame.drop(columns=["MedHouseVal"]).to_numpy(dtype=float)
    y = frame["MedHouseVal"].to_numpy(dtype=float)
    return X, y, list(frame.drop(columns=["MedHouseVal"]).columns)


def plot_cost(cost_history, filename: str, title: str):
    plt.figure(figsize=(9, 5))
    plt.plot(cost_history, linewidth=1.5)
    plt.title(title)
    plt.xlabel("Training iteration")
    plt.ylabel("Mean squared error")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / filename, dpi=160)
    plt.close()


def run_experiment(label, X_train, X_test, y_train, y_test, feature_names, learning_rate):
    model = LinearRegressionScratch(learning_rate=learning_rate, n_iterations=3000)
    model.fit(X_train, y_train)
    scratch_predictions = model.predict(X_test)
    scratch_metrics = manual_metrics(y_test, scratch_predictions)

    sklearn_model = LinearRegression()
    sklearn_model.fit(X_train, y_train)
    sklearn_predictions = sklearn_model.predict(X_test)
    sklearn_metrics = manual_metrics(y_test, sklearn_predictions)

    plot_cost(
        model.cost_history,
        f"{label.lower().replace(' ', '_')}_cost_convergence.png",
        f"{label}: Gradient Descent Cost Convergence",
    )

    result = {
        "scratch": scratch_metrics,
        "sklearn": sklearn_metrics,
        "scratch_final_training_cost": float(model.cost_history[-1]),
        "scratch_coefficients_standardized": model.coefficients_standardized_.tolist(),
        "sklearn_coefficients_original_scale": sklearn_model.coef_.tolist(),
        "features": feature_names,
    }
    return result


def main():
    X, y, feature_names = load_dataset()

    # Fixed random seed makes the split reproducible.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Simple regression: one continuous feature (median income).
    income_index = feature_names.index("MedInc")
    simple_result = run_experiment(
        "Simple Regression",
        X_train[:, [income_index]],
        X_test[:, [income_index]],
        y_train,
        y_test,
        ["MedInc"],
        learning_rate=0.03,
    )

    # Multiple regression: all eight dataset features.
    multiple_result = run_experiment(
        "Multiple Regression",
        X_train,
        X_test,
        y_train,
        y_test,
        feature_names,
        learning_rate=0.03,
    )

    results = {
        "dataset": "California Housing",
        "rows": int(len(y)),
        "train_rows": int(len(y_train)),
        "test_rows": int(len(y_test)),
        "simple_regression": simple_result,
        "multiple_regression": multiple_result,
    }

    output_path = OUTPUT_DIR / "metrics.json"
    output_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== TEST SET RESULTS (metrics calculated manually) ===")
    for name, result in [
        ("Simple regression", simple_result),
        ("Multiple regression", multiple_result),
    ]:
        print(f"\n{name}")
        print(
            f"Scratch NumPy: MSE={result['scratch']['mse']:.6f}, "
            f"R²={result['scratch']['r2']:.6f}"
        )
        print(
            f"Scikit-learn:  MSE={result['sklearn']['mse']:.6f}, "
            f"R²={result['sklearn']['r2']:.6f}"
        )

    print(f"\nSaved metrics: {output_path}")
    print(f"Saved plots: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
