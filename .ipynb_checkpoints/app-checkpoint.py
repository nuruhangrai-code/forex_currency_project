import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os 
from tensorflow.keras.models import load_model

# =========================
# TITLE
# =========================
st.title("Forex Currency Prediction App")


# LOAD DATA
# =========================
BASE_DIR = os.path.dirname(os.path.abspath(__file__)) 
csv_path = os.path.join(BASE_DIR, "Foreign_Exchange_Rates.csv")
df = pd.read_csv(csv_path)

df.columns = df.columns.str.strip() 

df['Time Serie'] = pd.to_datetime(df['Time Serie'], errors='coerce')
df = df.dropna(subset=['Time Serie'])
df = df.set_index('Time Serie')
df = df.sort_index()
st.write(df.columns) 

for col in df.columns:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df = df.ffill()  


currency = st.selectbox("Select Currency Pair", df.columns)
steps = st.slider("Forecast Days", 1, 60, 30)

# =========================
# MANUAL MODEL CONFIG (EDIT THIS BASED ON YOUR SAVED FILES)
# =========================
MODEL_CONFIG = {

    # Example entries (EDIT to match YOUR files exactly)

    "EURO AREA - EURO/US$": {
        "type": "arima",
        "file": "EURO_AREA_-_EUROUS$_ARIMA.pkl"
    },

    "NEW ZEALAND - NEW ZELAND DOLLAR/US$": {
        "type": "lstm",
        "file": "NEW_ZEALAND_-_NEW_ZELAND_DOLLARUS$_LSTM.keras",
        "scaler": "NEW_ZEALAND_-_NEW_ZELAND_DOLLARUS$_scaler.pkl" 
    },

    "SOUTH AFRICA - RAND/US$": {
        "type": "autots",
        "file": "SOUTH_AFRICA_-_RANDUS$_AutoTS.pkl"
    },

    "MALAYSIA - RINGGIT/US$": {
        "type": "prophet",
        "file": "MALAYSIA_-_RINGGITUS$_Prophet.pkl" 
    },

    "SRI LANKA - SRI LANKAN RUPEE/US$": {
        "type": "xgb",
        "file": "SRI_LANKA_-_SRI_LANKAN_RUPEEUS$_XGBoost.pkl" 
    },

    "UNITED KINGDOM - UNITED KINGDOM POUND/US$": {
        "type": "lstm",
        "file": "UNITED_KINGDOM_-_UNITED_KINGDOM_POUNDUS$_LSTM.keras",
        "scaler": "UNITED_KINGDOM_-_UNITED_KINGDOM_POUNDUS$_scaler.pkl"
    },

    "AUSTRALIA - AUSTRALIAN DOLLAR/US$": {
        "type": "arima",
        "file": "AUSTRALIA_-_AUSTRALIAN_DOLLARUS$_ARIMA.pkl"
    },

    "BRAZIL - REAL/US$": {
        "type": "lstm",
        "file": "BRAZIL_-_REALUS$_LSTM.keras",
        "scaler": "BRAZIL_-_REALUS$_scaler.pkl"
    },

    "CANADA - CANADIAN DOLLAR/US$": {
        "type": "arima",
        "file": "CANADA_-_CANADIAN_DOLLARUS$_ARIMA.pkl"
    },

    "CHINA - YUAN/US$": {
        "type": "arima",
        "file": "CHINA_-_YUANUS$_ARIMA.pkl" 
    },

    "HONG KONG - HONG KONG DOLLAR/US$": {
        "type": "lstm",
        "file": "HONG_KONG_-_HONG_KONG_DOLLARUS$_LSTM.keras",
        "scaler": "HONG_KONG_-_HONG_KONG_DOLLARUS$_scaler.pkl"
    },

    "INDIA - INDIAN RUPEE/US$": {
        "type": "arima",
        "file": "INDIA_-_INDIAN_RUPEEUS$_ARIMA.pkl"
    },

    "KOREA - WON/US$": {
        "type": "arima",
        "file": "KOREA_-_WONUS$_ARIMA.pkl"
    },

    "MEXICO - MEXICAN PESO/US$": {
        "type": "arima",
        "file": "MEXICO_-_MEXICAN_PESOUS$_ARIMA.pkl"
    },

    "SINGAPORE - SINGAPORE DOLLAR/US$": {
        "type": "arima",
        "file": "SINGAPORE_-_SINGAPORE_DOLLARUS$_ARIMA.pkl"
    },

    "DENMARK - DANISH KRONE/US$": {
        "type": "arima",
        "file": "DENMARK_-_DANISH_KRONEUS$_ARIMA.pkl"
    },

    "JAPAN - YEN/US$": {
        "type": "arima",
        "file": "JAPAN_-_YENUS$_ARIMA.pkl"
    },

    "NORWAY - NORWEGIAN KRONE/US$": {
        "type": "arima",
        "file": "NORWAY_-_NORWEGIAN_KRONEUS$_ARIMA.pkl"
    },

    "SWEDEN - KRONA/US$": {
        "type": "lstm",
        "file": "SWEDEN_-_KRONAUS$_LSTM.keras",
        "scaler": "SWEDEN_-_KRONAUS$_scaler.pkl"
    },

    "SWITZERLAND - FRANC/US$": {
        "type": "arima",
        "file": "SWITZERLAND_-_FRANCUS$_ARIMA.pkl"
    },

    "TAIWAN - NEW TAIWAN DOLLAR/US$": {
        "type": "autots",
        "file": "TAIWAN_-_NEW_TAIWAN_DOLLARUS$_AutoTS.pkl"
    },

    "THAILAND - BAHT/US$": {
        "type": "arima",
        "file": "THAILAND_-_BAHTUS$_ARIMA.pkl"
    },
} 

# =========================
# LOAD MODEL
# =========================
def load_model_for_currency(currency):

    config = MODEL_CONFIG.get(currency)

    if config is None:
        st.error(f"No config found for {currency}")
        return None, None

    try:
        model_type = config["type"]

        if model_type == "lstm":
            model_path = os.path.join(BASE_DIR, "models", config['file'])
            scaler_path = os.path.join(BASE_DIR, "models", config['scaler'])

            model = load_model(model_path)
            scaler = joblib.load(scaler_path)

            return (model, scaler), "lstm"

        # Other models
        model_path = os.path.join(BASE_DIR, "models", config['file'])
        model = joblib.load(model_path)

        return model, model_type

    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None

   

 
# =========================
# FORECAST FUNCTION
# =========================
def make_forecast(currency, steps):

    model_data, model_type = load_model_for_currency(currency)

    if model_data is None:
        st.error("Model not found for this currency")
        return None

    series = df[currency].dropna()

    # ===== ARIMA =====
    if model_type == "arima":
        return model_data.forecast(steps=steps)

    # ===== XGBOOST =====
    elif model_type == "xgb":
        last_vals = series.values[-5:] 
        preds = []

        for _ in range(steps):
            pred = model_data.predict(last_vals.reshape(1, -1))[0]
            preds.append(pred)
            last_vals = np.roll(last_vals, -1)
            last_vals[-1] = pred

        return preds

    # ===== LSTM =====
    elif model_type == "lstm":
        model, scaler = model_data

        last_values = series.values[-5:] 
        input_seq = scaler.transform(last_values.reshape(-1,1))

        preds = []

        for _ in range(steps):
            pred = model.predict(input_seq.reshape(1,5,1), verbose=0)[0][0]
            preds.append(pred)
            input_seq = np.append(input_seq[1:], [[pred]], axis=0) 

        return scaler.inverse_transform(
            np.array(preds).reshape(-1,1)
        ).flatten()

    # ===== PROPHET =====
    elif model_type == "prophet":
        future = model_data.make_future_dataframe(periods=steps)
        forecast = model_data.predict(future)

        return forecast['yhat'].iloc[-steps:].values 

    # ===== AUTOTS =====
    elif model_type == "autots":
        prediction = model_data.predict(forecast_length=steps)
        return prediction.forecast.iloc[:, 0].values


# =========================
# RUN APP
# =========================
if st.button("Predict"):

    with st.spinner("Generating forecast..."):
        forecast = make_forecast(currency, steps)

    if forecast is not None:

        st.success("Forecast generated successfully!")

        # Forecast dataframe
        forecast_df = pd.DataFrame({
            "Day": range(1, steps+1),
            "Prediction": forecast
        })

        # Get last real data
        history = df[currency].dropna().tail(50)

        # Create combined plot
        st.subheader("Forecast vs Historical Data")

        chart_df = pd.DataFrame({
            "Historical": history
        })

        # Extend index for forecast
        forecast_index = range(len(history), len(history) + steps)

        forecast_series = pd.Series(forecast, index=forecast_index)

        combined_df = pd.concat([
            chart_df,
            forecast_series.rename("Forecast")
        ], axis=1)

        st.line_chart(combined_df)

        # Show table
        st.subheader("Forecast Values") 
        st.dataframe(forecast_df) 
