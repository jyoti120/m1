import streamlit as st

# Check matplotlib
try:
    import matplotlib.pyplot as plt
except ModuleNotFoundError:
    raise ModuleNotFoundError("matplotlib is not installed. Run: pip install matplotlib")

# Check yfinance
try:
    import yfinance as yf
except ModuleNotFoundError:
    raise ModuleNotFoundError("yfinance is not installed. Run: pip install yfinance")

import pandas as pd
import warnings
warnings.filterwarnings("ignore")

# Optional pmdarima
try:
    import pmdarima as pm
    PMDARIMA = True
except:
    PMDARIMA = False

import statsmodels.api as sm

# -------------------------
# Fetch Monthly Data
# -------------------------
def get_monthly_data(ticker, start, end):
    df = yf.download(ticker, start=start, end=end, progress=False)
    monthly = df["Adj Close"].resample("M").last().dropna()
    monthly.index = monthly.index.to_period("M").to_timestamp("M")
    return monthly

# -------------------------
# Fit ARIMA model
# -------------------------
def fit_arima(series):
    if PMDARIMA:
        model = pm.auto_arima(series, seasonal=True, m=12, suppress_warnings=True)
        fitted = pd.Series(model.predict_in_sample(), index=series.index)
        return model, fitted
    else:
        mod = sm.tsa.statespace.SARIMAX(series,
                                        order=(1,1,1),
                                        seasonal_order=(1,1,1,12))
        res = mod.fit(disp=False)
        fitted = pd.Series(res.fittedvalues, index=series.index)
        return res, fitted

# -------------------------
# Streamlit UI
# -------------------------
st.title("Dabur ARIMA Forecasting App")

project = st.sidebar.selectbox("Choose Project", [
    "Project 1 (2010–2018 → Forecast 2019)",
    "Project 2 (2021–2025 → Forecast 2026)"
])

ticker = st.sidebar.text_input("Ticker Symbol", "DABUR.NS")

if st.sidebar.button("Run Model"):

    if project.startswith("Project 1"):
        start = "2010-01-01"
        end = "2019-01-01"
        forecast_months = 12
    else:
        start = "2021-01-01"
        end = "2026-01-01"
        forecast_months = 12

    data = get_monthly_data(ticker, start, end)

    # -------------------------
    # Graph 1
    # -------------------------
    st.subheader("Graph 1 — Monthly Price Change")
    fig1, ax1 = plt.subplots(figsize=(10,5))
    ax1.plot(data, label="Price")
    ax1.set_title("Monthly Price Chart")
    st.pyplot(fig1)

    # Fit ARIMA
    model, fitted = fit_arima(data)

    # Forecast
    last = data.index.max()
    future_idx = pd.date_range(last + pd.offsets.MonthEnd(1),
                               periods=forecast_months,
                               freq="M")

    if PMDARIMA:
        forecast = pd.Series(model.predict(forecast_months), index=future_idx)
    else:
        pred = model.get_forecast(steps=forecast_months)
        forecast = pd.Series(pred.predicted_mean, index=future_idx)

    # -------------------------
    # Graph 2
    # -------------------------
    st.subheader("Graph 2 — ARIMA Overlap (Actual vs Fitted vs Forecast)")
    fig2, ax2 = plt.subplots(figsize=(10,5))
    ax2.plot(data, label="Actual")
    ax2.plot(fitted, label="Fitted", linestyle="--")
    ax2.plot(forecast, label="Forecast", marker="o")
    ax2.legend()
    st.pyplot(fig2)

    # -------------------------
    # Graph 3
    # -------------------------
    st.subheader("Graph 3 — Forecast Only")
    fig3, ax3 = plt.subplots(figsize=(10,5))
    ax3.plot(forecast, marker="o")
    ax3.set_title("Forecast Chart")
    st.pyplot(fig3)
