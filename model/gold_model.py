import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.preprocessing import PolynomialFeatures


def _fit_trend_model(data, degree: int = 2, window: int = 120):
    """Fit a polynomial trend model on the most recent data.

    Returns (model, transformer, recent_data).
    """
    data = data.sort_values("Date").reset_index(drop=True)
    recent = data.tail(window).reset_index(drop=True)

    X = np.arange(len(recent)).reshape(-1, 1)
    y = recent["Price"].values

    if len(X) < 2:
        raise ValueError("Not enough data points to build a prediction model.")

    use_poly = degree > 1 and len(X) >= (degree + 1)
    poly = PolynomialFeatures(degree=degree, include_bias=False) if use_poly else None
    X_model = poly.fit_transform(X) if poly is not None else X

    model = LinearRegression()
    model.fit(X_model, y)

    return model, poly, recent


def predict_gold(data, days: int, degree: int = 2, window: int = 120):
    """Predict a single future price point.

    Args:
        data: DataFrame with 'Date' and 'Price' columns.
        days: How many calendar days ahead to predict.
        degree: Polynomial degree for trend fitting.
        window: How many recent days to use for fitting.

    Returns:
        (future_price, future_date, accuracy_percent)
    """
    model, poly, recent = _fit_trend_model(data, degree=degree, window=window)

    last_idx = len(recent) - 1
    future_idx = np.array([[last_idx + days]])

    if poly is not None:
        future_X = poly.transform(future_idx)
        X_model = poly.transform(np.arange(len(recent)).reshape(-1, 1))
    else:
        future_X = future_idx
        X_model = np.arange(len(recent)).reshape(-1, 1)

    future_price = float(model.predict(future_X)[0])
    future_date = recent["Date"].iloc[-1] + pd.Timedelta(days=days)

    y_pred = model.predict(X_model)
    accuracy = float(r2_score(recent["Price"].values, y_pred) * 100)

    return future_price, future_date, round(accuracy, 2)


def predict_next_7_days(data, degree: int = 2, window: int = 120):
    """Forecast the next 7 calendar days."""
    model, poly, recent = _fit_trend_model(data, degree=degree, window=window)

    last_date = recent["Date"].iloc[-1]
    start_idx = len(recent)

    future_indices = np.arange(start_idx, start_idx + 7).reshape(-1, 1)
    if poly is not None:
        future_X = poly.transform(future_indices)
    else:
        future_X = future_indices

    future_prices = model.predict(future_X)

    forecast = []
    for i, price in enumerate(future_prices, start=1):
        forecast.append({
            "date": (last_date + pd.Timedelta(days=i)).strftime("%d-%m-%Y"),
            "price": round(float(price), 2)
        })

    return forecast
