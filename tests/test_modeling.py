import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from amazon_project.modeling import fit_price_model, prepare_features
from amazon_project.visualization import plot_regression_results


@pytest.fixture
def price_df() -> pd.DataFrame:
    """Products whose selling price is exactly half (A) or a quarter (B) of list."""
    actual = np.linspace(100, 10_000, 100)
    category = np.array(["A", "B"] * 50)
    return pd.DataFrame(
        {
            "actual_price": actual,
            "discounted_price": actual * np.where(category == "A", 0.5, 0.25),
            "main_category": category,
            "is_small_category": False,
        }
    )


def test_prepare_features(price_df: pd.DataFrame):
    price_df.loc[0, "is_small_category"] = True
    X, y = prepare_features(price_df)
    assert list(X.columns) == ["log_actual_price", "B"]
    assert len(X) == len(y) == 99
    assert "B" not in prepare_features(price_df, use_category=False)[0].columns


def test_fit_price_model_recovers_known_rule(price_df: pd.DataFrame):
    result = fit_price_model(price_df)
    assert result.r2 == pytest.approx(1.0)
    assert result.coefficients["log_actual_price"] == pytest.approx(1.0)
    assert result.coefficients["B"] == pytest.approx(np.log10(0.5))
    assert len(result.predictions) == 20


def test_fit_price_model_is_reproducible(price_df: pd.DataFrame):
    first = fit_price_model(price_df, use_category=False)
    second = fit_price_model(price_df, use_category=False)
    pd.testing.assert_frame_equal(first.predictions, second.predictions)


def test_plot_regression_results(price_df: pd.DataFrame):
    fig = plot_regression_results(fit_price_model(price_df).predictions)
    assert len(fig.axes) == 2
    plt.close(fig)
