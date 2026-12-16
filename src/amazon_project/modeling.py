"""Linear regression model: estimate a product's selling price from its list price.

The model works on log10 prices because prices are heavily right-skewed: on a log
scale the relationship between list price and selling price is close to a straight
line. Discount percentage is deliberately NOT an input, because selling price can be
calculated directly from list price and discount (the model would be cheating).

The dataset has no sales data, so this model says nothing about demand or revenue.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

RANDOM_SEED = 42


@dataclass
class RegressionResult:
    """A fitted model and how well it did on the test set."""

    model: LinearRegression
    coefficients: pd.Series  # one weight per input column
    intercept: float
    r2: float  # share of the variation in log price explained (1.0 is perfect)
    mae_log: float  # mean absolute error in log10 units
    error_factor: float  # 10 ** mae_log: typical "times too high or too low"
    predictions: pd.DataFrame  # actual and predicted selling price (₹), test set


def prepare_features(
    df: pd.DataFrame, use_category: bool = True
) -> tuple[pd.DataFrame, pd.Series]:
    """Build the model inputs (X) and the target (y).

    Args:
        df: Cleaned data with 'actual_price', 'discounted_price', 'main_category'
            and 'is_small_category'.
        use_category: If True, add one 0/1 column per category (multiple
            regression). If False, use list price only (simple regression).

    Returns:
        X (inputs) and y (log10 of the selling price).
    """
    # Categories with fewer than 5 products are too small to learn from.
    data = df[~df["is_small_category"]].dropna(
        subset=["actual_price", "discounted_price"]
    )
    X = pd.DataFrame({"log_actual_price": np.log10(data["actual_price"].astype(float))})
    if use_category:
        # drop_first: the first category is the baseline the others compare to.
        dummies = pd.get_dummies(data["main_category"], drop_first=True, dtype=float)
        X = X.join(dummies)
    y = np.log10(data["discounted_price"].astype(float)).rename("log_selling_price")
    return X, y


def fit_price_model(
    df: pd.DataFrame,
    use_category: bool = True,
    test_size: float = 0.2,
    seed: int = RANDOM_SEED,
) -> RegressionResult:
    """Train on part of the data and score the model on the rest.

    Args:
        df: Cleaned data (see `prepare_features`).
        use_category: Include category as an input.
        test_size: Share of products held back for testing.
        seed: Fixed random seed, so the split is the same every run.

    Returns:
        The fitted model with its coefficients, scores and test predictions.
    """
    X, y = prepare_features(df, use_category=use_category)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=seed
    )
    model = LinearRegression().fit(X_train, y_train)
    predicted = model.predict(X_test)
    mae_log = float(mean_absolute_error(y_test, predicted))
    return RegressionResult(
        model=model,
        coefficients=pd.Series(model.coef_, index=X.columns),
        intercept=float(model.intercept_),
        r2=float(r2_score(y_test, predicted)),
        mae_log=mae_log,
        error_factor=10**mae_log,
        predictions=pd.DataFrame(
            {"actual": 10**y_test, "predicted": 10**predicted}, index=y_test.index
        ),
    )
