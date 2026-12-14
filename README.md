# ML-1: Linear Regression from Scratch

A linear regression implementation built with **NumPy**, including the hypothesis function, mean squared error, gradient calculation, and batch gradient descent. The project supports both simple and multiple linear regression and compares the results against Scikit-learn's `LinearRegression`.

## Project objectives

- Implement linear regression mathematics using NumPy matrix operations.
- Support one-feature and multi-feature regression.
- Train and evaluate on a real-world continuous-target dataset.
- Plot the cost over gradient-descent iterations.
- Calculate test MSE and R² manually.
- Compare predictions and evaluation scores with Scikit-learn.

## Dataset

This project uses the **California Housing** dataset, a real-world regression dataset containing California district-level housing information.

The target is `MedHouseVal` (median house value, in units of $100,000). The eight input features include median income, house age, average rooms, average bedrooms, population, average occupancy, latitude, and longitude.

On the first run, Scikit-learn's dataset loader downloads the dataset and the project caches it at `data/california_housing.csv`. The dataset CSV is intentionally not committed to Git because it can be downloaded automatically.

## Project structure

```text
ML-1-Linear-Regression/
├── data/
│   └── .gitkeep
├── outputs/
│   └── (generated plots and metrics)
├── linear_regression.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Setup

Python 3.10 or newer is recommended.

```bash
# Clone your repository, then enter the project folder
cd ML-1-Linear-Regression

# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

For macOS/Linux, activate the environment with:

```bash
source .venv/bin/activate
```

## Run the project

```bash
python train.py
```

The script performs two experiments:

1. **Simple linear regression** using `MedInc` (median income) as the only feature.
2. **Multiple linear regression** using all eight features.

It uses an 80:20 train/test split with `random_state=42`. The feature mean and standard deviation are learned from the training set only, then reused to transform the test set. This avoids test-data leakage.

Generated files:

- `outputs/simple_regression_cost_convergence.png`
- `outputs/multiple_regression_cost_convergence.png`
- `outputs/metrics.json`

## Mathematics

### 1. Hypothesis function

For a single feature:

\[
h_\theta(x) = \theta_0 + \theta_1x
\]

For multiple features:

\[
h_\theta(X) = X\theta
\]

The design matrix `X` contains a leading column of ones for the intercept. `theta` contains the intercept and feature weights.

### 2. Mean squared error

For `m` training examples, the cost is:

\[
J(\theta) = \frac{1}{m}\sum_{i=1}^{m}
(h_\theta(x^{(i)}) - y^{(i)})^2
\]

The implementation computes this directly with NumPy:

```python
np.mean((y_pred - y_true) ** 2)
```

### 3. Gradient derivation

Starting from:

\[
J(\theta) = \frac{1}{m}\sum_{i=1}^{m}
(X\theta-y)^2
\]

The gradient with respect to the parameter vector is:

\[
\nabla_\theta J(\theta) =
\frac{2}{m}X^T(X\theta-y)
\]

In the implementation:

```python
errors = predictions - y
gradient = (2.0 / m) * (X_design.T @ errors)
```

### 4. Gradient descent update

Each iteration updates all parameters:

\[
\theta := \theta - \alpha \nabla_\theta J(\theta)
\]

Here, `alpha` is the learning rate. The implementation records the MSE after every update so the cost-convergence plots show whether training is progressing.

### 5. Evaluation metrics

Test mean squared error:

\[
MSE = \frac{1}{n}\sum_{i=1}^{n}(y_i-\hat y_i)^2
\]

Coefficient of determination:

\[
R^2 = 1 -
\frac{\sum_i(y_i-\hat y_i)^2}
{\sum_i(y_i-\bar y)^2}
\]

Both metrics are calculated manually in `manual_metrics()`; no Scikit-learn metric function is used.

## Scikit-learn comparison

Scikit-learn's `LinearRegression` is used only as a reference model after the NumPy implementation has been trained. Both models receive the same training and test split. Their test MSE and R² values are printed side by side.

The scratch model standardizes features and reports coefficients in standardized-feature space, while Scikit-learn's coefficients are in the original feature scale. Therefore, compare their predictions and test metrics directly; do not compare those coefficient arrays element by element without converting them to the same scale.

## Results

Run `python train.py` and copy the actual output into this section before submitting.

| Experiment | Model | Test MSE | Test R² |
|---|---|---:|---:|
| Simple (MedInc) | NumPy from scratch | _Add run result_ | _Add run result_ |
| Simple (MedInc) | Scikit-learn | _Add run result_ | _Add run result_ |
| Multiple (8 features) | NumPy from scratch | _Add run result_ | _Add run result_ |
| Multiple (8 features) | Scikit-learn | _Add run result_ | _Add run result_ |

### Cost convergence

After running the training script, add the generated plots here:

```markdown
![Simple regression cost convergence](outputs/simple_regression_cost_convergence.png)
![Multiple regression cost convergence](outputs/multiple_regression_cost_convergence.png)
```

## Implementation boundaries

- The hypothesis, MSE cost, gradient, parameter updates, prediction, and test metrics are implemented directly with NumPy.
- Scikit-learn is used for the allowed train/test split, dataset loading, and final `LinearRegression` sanity check.
- Pandas handles CSV loading and Matplotlib creates the plots.

## Author

**Your Name**

Built as part of the ML Fundamentals (ML-1) assignment.
