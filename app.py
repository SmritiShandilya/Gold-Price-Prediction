from flask import Flask, render_template, request
import pandas as pd
from model.gold_model import predict_gold, predict_next_7_days
import os
import matplotlib.pyplot as plt

app = Flask(__name__)

# ================= PATH SETUP =================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_PATH = os.path.join(BASE_DIR, "Gold Price.csv")
GRAPH_PATH = os.path.join(BASE_DIR, "static", "graph.png")

print("CSV file path:", CSV_PATH)

# ================= LOAD CSV =================
raw_data = pd.read_csv(CSV_PATH)
raw_data.columns = [c.lower().strip() for c in raw_data.columns]
print("CSV Columns:", raw_data.columns.tolist())

# ================= DETECT DATE COLUMN =================
date_col = None
for col in ['date', 'time', 'datetime', 'timestamp']:
    if col in raw_data.columns:
        date_col = col
        break

if date_col is None:
    raise Exception(" No date/time column found in CSV")

# ================= DETECT PRICE COLUMN =================
price_col = None
for col in ['close', 'price', 'closing_price']:
    if col in raw_data.columns:
        price_col = col
        break

if price_col is None:
    raise Exception("❌ No price column found in CSV")

# ================= PREPARE DATA =================
data = raw_data[[date_col, price_col]]
data.columns = ['Date', 'Price']

data['Date'] = pd.to_datetime(data['Date'], errors='coerce')
data = data.dropna()

# ================= DAILY AGGREGATION =================
data['Date'] = data['Date'].dt.date
data = data.groupby('Date')['Price'].mean().reset_index()
data['Date'] = pd.to_datetime(data['Date'])

# ================= SORT =================
data = data.sort_values('Date').reset_index(drop=True)

print("Final Data Range:", data['Date'].min(), "→", data['Date'].max())

# ================= GRAPH FUNCTION =================
def generate_graph(plot_data, period, future_date, future_price):
    plt.figure(figsize=(10, 4))

    if period == "daily":
        plot_data = plot_data.tail(30)
        title = "Gold Price Trend (Last 30 Days)"
    elif period == "weekly":
        plot_data = plot_data.tail(180)
        title = "Gold Price Trend (Last 6 Months)"
    else:
        plot_data = plot_data.tail(365)
        title = "Gold Price Trend (Last 1 Year)"

    plt.plot(
        plot_data['Date'],
        plot_data['Price'],
        color='gold',
        linewidth=2,
        label="Historical Price"
    )

    plt.scatter(
        future_date,
        future_price,
        color='red',
        s=90,
        label="Predicted Price"
    )

    plt.title(title)
    plt.xlabel("Date")
    plt.ylabel("Price")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(GRAPH_PATH)
    plt.close()

# ================= FLASK ROUTE =================
@app.route("/", methods=["GET", "POST"])
def index():
    # --- defaults for first load ---
    last_date = data['Date'].iloc[-1]
    last_price = float(data['Price'].iloc[-1])

    # Quick trend statistics (used in the UI)
    def _pct_change(days: int):
        if len(data) > days:
            prev_price = float(data['Price'].iloc[-1 - days])
            return f"{(last_price / prev_price - 1) * 100:+.2f}%"
        return None

    change_7d = _pct_change(7)
    change_15d = _pct_change(15)
    year_high = round(float(data['Price'].max()), 2)

    selected_date = last_date
    period = "daily"

    prediction = None
    forecast = None
    expected_high = None
    expected_low = None
    volatility = None
    predicted_trend = None
    trend_direction = "Stable"
    trend_nature = "flat"
    accuracy = None

    # Ensure a graph exists on first load
    if not os.path.exists(GRAPH_PATH):
        generate_graph(data, period, last_date, last_price)

    if request.method == "POST":
        # user selects a target date (used to filter the year) and a horizon
        date_str = request.form.get("date", "")
        try:
            selected_date = pd.to_datetime(date_str, errors="coerce")
            if pd.isna(selected_date):
                selected_date = last_date
        except Exception:
            selected_date = last_date

        selected_year = selected_date.year
        period = request.form.get("period", "daily").lower().strip()
        if period not in ("daily", "weekly", "monthly"):
            period = "daily"

        days_map = {"daily": 1, "weekly": 7, "monthly": 30}
        days = days_map.get(period, 7)

        # filter by year (if a date was selected)
        filtered_data = data[data['Date'].dt.year == selected_year]
        if filtered_data.empty:
            filtered_data = data

        # prediction
        predicted_price, future_date, accuracy = predict_gold(filtered_data, days)
        prediction = round(predicted_price, 2)

        # graph + forecast table
        generate_graph(filtered_data, period, future_date, predicted_price)
        forecast = predict_next_7_days(filtered_data)

        # trend / stats
        last_actual = float(filtered_data['Price'].iloc[-1])
        diff = prediction - last_actual
        if diff > 0:
            predicted_trend = "upward"
            trend_direction = "Upward"
            trend_nature = "bullish"
        elif diff < 0:
            predicted_trend = "downward"
            trend_direction = "Downward"
            trend_nature = "bearish"
        else:
            predicted_trend = "stable"
            trend_direction = "Stable"
            trend_nature = "flat"

        prices = [f["price"] for f in forecast] + [prediction]
        expected_high = round(max(prices), 2) if prices else None
        expected_low = round(min(prices), 2) if prices else None
        volatility_pct = ((expected_high - expected_low) / last_actual * 100) if last_actual else 0
        if volatility_pct < 0.5:
            volatility = "Low"
        elif volatility_pct < 1.5:
            volatility = "Moderate"
        else:
            volatility = "High"

    selected_date_input = selected_date.strftime("%Y-%m-%d") if hasattr(selected_date, "strftime") else str(selected_date)
    selected_date_label = selected_date.strftime("%d-%m-%Y") if hasattr(selected_date, "strftime") else str(selected_date)

    base_rate = prediction if prediction is not None else last_price

    return render_template(
        "index.html",
        last_date=last_date.strftime("%d-%m-%Y"),
        last_price=round(last_price, 2),
        prediction=prediction,
        forecast=forecast,
        selected_date=selected_date_label,
        selected_date_input=selected_date_input,
        period=period,
        predicted_trend=predicted_trend,
        expected_high=expected_high,
        expected_low=expected_low,
        volatility=volatility,
        trend_direction=trend_direction,
        trend_nature=trend_nature,
        base_rate=round(base_rate, 2),
        change_7d=change_7d,
        change_15d=change_15d,
        year_high=year_high,
        show_sections=prediction is not None,
        accuracy=accuracy,
    )

# ================= RUN =================
if __name__ == "__main__":
    app.run(debug=True)
