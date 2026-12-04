"""Team 12 — Bike-sharing demand predictor with SHAP explanation.

Run locally:  streamlit run app.py
"""
import datetime as dt
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

from team12_features import RAW_FEATURES, build_pipeline, selected_feature_names
from team12_plots import shap_waterfall

HERE = Path(__file__).parent
MODEL_FILE = HERE / "team12_best_pipeline.joblib"
DATA_FILE = HERE / "hour.csv"

# Dataset scaling (from the UCI Readme): temp = (t + 8) / 47, atemp = (t + 16) / 66, hum / 100, wind / 67
T_MIN, T_MAX, AT_MIN, AT_MAX, WIND_MAX = -8, 39, -16, 50, 67
WEATHER = {1: "1 · Clear / few clouds", 2: "2 · Mist / cloudy", 3: "3 · Light rain or snow", 4: "4 · Heavy rain, storm"}
NICE = {
    "hr_sin": "hour (sin part)", "hr_cos": "hour (cos part)", "rush_hour": "rush hour",
    "yr": "year 2012", "temp": "temperature", "hum": "humidity", "windspeed": "wind",
    "workingday": "working day", "holiday": "holiday", "mnth": "month", "weekday": "day",
    "season_1": "winter season", "season_2": "spring season", "season_3": "summer season",
    "season_4": "fall season", "weathersit_1": "clear weather", "weathersit_2": "mist / cloudy",
    "weathersit_3": "rain or snow",
}

st.set_page_config(page_title="Team 12 · Bike demand + SHAP", page_icon="🚲", layout="wide")


@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)


@st.cache_resource
def load_model():
    try:
        return joblib.load(MODEL_FILE), "loaded from team12_best_pipeline.joblib"
    except Exception as e:  # e.g. library version mismatch on the server: retrain the same pipeline
        from sklearn.model_selection import train_test_split
        from xgboost import XGBRegressor
        df = load_data()
        X = df[RAW_FEATURES]; y = df["cnt"]
        X_tr, _, y_tr, _ = train_test_split(X, y, test_size=0.2, random_state=42)
        params = dict(n_estimators=500, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                      min_child_weight=10, reg_alpha=0.0, reg_lambda=1.0)
        pipe = build_pipeline(XGBRegressor(random_state=42, n_jobs=2, tree_method="hist", **params)).fit(X_tr, y_tr)
        return pipe, f"retrained on start ({type(e).__name__} while loading the saved file)"


@st.cache_resource
def load_explainer(_pipe):
    return shap.TreeExplainer(_pipe.named_steps["model"])


df = load_data()
pipe, model_source = load_model()
explainer = load_explainer(pipe)
names = selected_feature_names(pipe)

# calendar facts from the dataset: season and holiday for each date
cal = df.drop_duplicates("dteday").set_index("dteday")[["season", "holiday"]]

EXAMPLES = {
    "Custom input": None,
    "Test row: Sat 2 Jul 2011, 22:00 (accurate prediction)": ("2011-07-02", 22),
    "Test row: Wed 29 Feb 2012, 08:00 (largest error)": ("2012-02-29", 8),
    "Test row: Sat 7 Jul 2012, 15:00 (hot summer weekend)": ("2012-07-07", 15),
}


def apply_example():
    ex = EXAMPLES[st.session_state.example]
    if ex is None:
        return
    row = df[(df.dteday == ex[0]) & (df.hr == ex[1])].iloc[0]
    st.session_state.date = dt.date.fromisoformat(ex[0])
    st.session_state.hour = int(row.hr)
    st.session_state.weather = int(row.weathersit)
    st.session_state.temp_c = float(round(row.temp * (T_MAX - T_MIN) + T_MIN))
    st.session_state.hum_pct = int(round(row.hum * 100))
    st.session_state.wind = int(round(row.windspeed * WIND_MAX))
    st.session_state.holiday = bool(row.holiday)
    # remember the exact dataset values, so the example gives exactly the notebook prediction
    st.session_state.exact = dict(key=_inputs_key_from(row), temp=row.temp, atemp=row.atemp, hum=row.hum, windspeed=row.windspeed)


def _inputs_key_from(row):
    return (row.dteday, int(row.hr), int(row.weathersit), float(round(row.temp * (T_MAX - T_MIN) + T_MIN)),
            int(round(row.hum * 100)), int(round(row.windspeed * WIND_MAX)), bool(row.holiday))


defaults = dict(example="Custom input", date=dt.date(2012, 5, 10), hour=8, weather=1,
                temp_c=20.0, hum_pct=55, wind=13, holiday=False)
for k, v in defaults.items():
    st.session_state.setdefault(k, v)

st.title("🚲 How many bikes will be rented in this hour?")
st.caption("Team 12 · MSc Machine Learning · Capital Bikeshare, Washington D.C. (UCI Bike Sharing Dataset, 2011–2012). "
           "Model: tuned XGBoost inside our scikit-learn pipeline. Explanation: SHAP TreeExplainer.")

left, right = st.columns([1, 1.6], gap="large")

with left:
    st.subheader("1 · Input")
    st.selectbox("Start from an example (real test-set rows) or enter your own values",
                 list(EXAMPLES), key="example", on_change=apply_example)
    st.date_input("Date (the model only knows 2011–2012)", key="date",
                  min_value=dt.date(2011, 1, 1), max_value=dt.date(2012, 12, 31))
    st.slider("Hour of day", 0, 23, key="hour", format="%d:00")
    st.selectbox("Weather", list(WEATHER), format_func=WEATHER.get, key="weather")
    st.slider("Temperature (°C)", float(T_MIN), float(T_MAX), step=1.0, key="temp_c", format="%.0f °C",
              help="Limited to the range seen in training: −8 °C to 39 °C.")
    st.slider("Humidity (%)", 0, 100, key="hum_pct", format="%d %%")
    st.slider("Wind speed (km/h)", 0, 57, key="wind", format="%d km/h", help="Training data maximum is about 57 km/h.")
    st.checkbox("Public holiday", key="holiday",
                help="Filled in automatically for examples; you can change it.")

# ---- build the 12 raw columns exactly as in hour.csv ----
d = st.session_state.date
iso = d.isoformat()
season = int(cal.loc[iso, "season"]) if iso in cal.index else int({12: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2, 6: 3, 7: 3, 8: 3, 9: 4, 10: 4, 11: 4}[d.month])
weekday = (d.weekday() + 1) % 7                       # dataset: 0 = Sunday
holiday = int(st.session_state.holiday)
workingday = int(weekday not in (0, 6) and not holiday)
temp_c = st.session_state.temp_c
row = pd.DataFrame([{
    "season": season, "yr": d.year - 2011, "mnth": d.month, "hr": st.session_state.hour,
    "holiday": holiday, "weekday": weekday, "workingday": workingday,
    "weathersit": st.session_state.weather,
    "temp": (temp_c - T_MIN) / (T_MAX - T_MIN),
    "atemp": (temp_c - AT_MIN) / (AT_MAX - AT_MIN),        # not used by the model (dropped in the pipeline)
    "hum": st.session_state.hum_pct / 100, "windspeed": st.session_state.wind / WIND_MAX,
}])[RAW_FEATURES]

current_key = (iso, st.session_state.hour, st.session_state.weather, float(temp_c), st.session_state.hum_pct,
               st.session_state.wind, bool(holiday))
exact = st.session_state.get("exact")
if exact and exact["key"] == current_key:          # unchanged example -> use the exact values from hour.csv
    for c in ("temp", "atemp", "hum", "windspeed"):
        row[c] = exact[c]

pred = float(pipe.predict(row)[0])
x_t = pipe[:-1].transform(row)
sv = explainer.shap_values(x_t)[0]
base = float(np.ravel(explainer.expected_value)[0])

with right:
    st.subheader("2 · Prediction")
    c1, c2, c3 = st.columns(3)
    c1.metric("Predicted rentals in this hour", f"{max(pred, 0):.0f} bikes")
    c2.metric("Average hour (model base value)", f"{base:.0f} bikes")
    actual = df[(df.dteday == iso) & (df.hr == st.session_state.hour)]
    ex = EXAMPLES[st.session_state.example]
    if ex is not None and actual.shape[0] and st.session_state.weather == int(actual.weathersit.iloc[0]):
        c3.metric("Actually rented (from data)", f"{int(actual.cnt.iloc[0])} bikes")
        c3.caption(f"actual − predicted = {int(actual.cnt.iloc[0]) - pred:+.0f} bikes")
    st.caption(f"{d.strftime('%A %d %B %Y')}, {st.session_state.hour}:00 · "
               f"{'working day' if workingday else 'weekend / holiday'} · season {season}")

    st.subheader("3 · Why? SHAP explanation")
    # readable labels with real values (°C, %, km/h, hour) instead of standardised numbers
    hour = st.session_state.hour
    real = {"temp": f"{temp_c:.0f} °C", "hum": f"{st.session_state.hum_pct} %", "windspeed": f"{st.session_state.wind} km/h",
            "mnth": d.strftime("%B"), "weekday": d.strftime("%A"), "hr_sin": f"{hour}:00", "hr_cos": f"{hour}:00"}
    def label(n, v):
        if n in real:
            return f"{NICE.get(n, n)} = {real[n]}"
        return f"{NICE.get(n, n)}: {'yes' if v > 0.5 else 'no'}"
    labels = [label(n, v) for n, v in zip(names, x_t[0])]
    fig = shap_waterfall(sv, base, labels, max_display=10)
    st.pyplot(fig, clear_figure=True)

    contrib = pd.Series(sv, index=names).sort_values(key=np.abs, ascending=False)
    lines = []
    for f, v in contrib.head(3).items():
        lines.append(f"- **{label(f, x_t[0][names.index(f)])}** {'raises' if v > 0 else 'lowers'} the prediction by **{abs(v):.0f} bikes**")
    st.markdown(
        f"**In plain words:** the model starts from an average hour (**{base:.0f} bikes**) and adds or removes "
        f"bikes for each feature. The three biggest effects for this input:\n" + "\n".join(lines) +
        f"\n\nAll effects together give **{pred:.0f} bikes**. Red bars push the prediction up, blue bars push it down. "
        "SHAP shows what the model relies on, not cause and effect."
    )

with st.expander("What the model receives (12 raw columns, dataset scale)"):
    st.dataframe(row, hide_index=True)
    st.caption(f"Model {model_source}. Preprocessing (missing values, sin/cos hour, rush-hour flag, scaling, "
               "one-hot encoding, SelectKBest) runs inside the saved pipeline.")
with st.expander("Limits of this model"):
    st.markdown(
        "- Trained on **2011–2012** only. Demand grew 55% from 2011 to 2012, and tree models cannot predict "
        "above the range they saw, so the model will under-predict later years.\n"
        "- Weather is recorded once per hour; sudden rain inside the hour is not visible to the model.\n"
        "- Inputs are limited to the training range (temperature −8…39 °C, wind ≤ 57 km/h).")
