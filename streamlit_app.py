"""Streamlit deployment of the Weather-Aware Bike Rental Demand Prediction.

Same model, same validation, same numbers as the local Flask interface
(bike/app.py): the scenario is checked by bike.app.validate() and scored
by bike.model.predict(). The trained model file (37 MB) is not committed
to Git, so on first load this app downloads the UCI dataset and retrains
with the exact procedure in bike/train.py — chronological splits, lowest
validation MAE wins — then caches the fitted pipeline for the session.
"""
import json
from datetime import date

import joblib
import streamlit as st
from sklearn.metrics import mean_absolute_error

from bike.app import EXAMPLE, validate
from bike.data import LIMITS, ROOT, load_data
from bike.model import candidates, fit_model, predict

st.set_page_config(page_title="Weather-Aware Bike Rental Demand Prediction",
                   page_icon="🚲", layout="wide")


@st.cache_resource(show_spinner="Preparing the model (first load only)…")
def get_model():
    saved = ROOT / "artifacts/model.joblib"
    if saved.exists():
        return joblib.load(saved)
    frame = load_data()  # downloads the UCI dataset if missing
    train = frame.iloc[:6132]
    validation = frame.iloc[6132:7440]
    fitted = {}
    for name, estimator in candidates().items():
        model = fit_model(name, estimator, train)
        mae = mean_absolute_error(validation.rentals, predict(model, validation))
        fitted[name] = (mae, model)
    return min(fitted.values(), key=lambda item: item[0])[1]


@st.cache_data
def get_summary():
    return json.loads((ROOT / "reports/metrics.json").read_text())


FIELDS = [
    ("temperature", "Temperature (°C)", 0.5),
    ("humidity", "Humidity (%)", 1.0),
    ("wind_speed", "Wind speed (m/s)", 0.1),
    ("visibility", "Visibility (10 m units)", 10.0),
    ("dew_point", "Dew point (°C)", 0.5),
    ("solar", "Solar radiation (MJ/m²)", 0.1),
    ("rainfall", "Rainfall (mm)", 0.1),
    ("snowfall", "Snowfall (cm)", 0.1),
]


def load_example():
    st.session_state["date"] = date.fromisoformat(EXAMPLE["date"])
    st.session_state["hour"] = int(EXAMPLE["hour"])
    for field, _, _ in FIELDS:
        st.session_state[field] = float(EXAMPLE[field])
    st.session_state["operating"] = EXAMPLE["operating"]
    st.session_state["holiday"] = EXAMPLE["holiday"]


if "date" not in st.session_state:
    load_example()

st.title("🚲 Weather-Aware Bike Rental Demand Prediction")
st.caption(
    "Estimates the total bikes rented across Seoul's bike-sharing system "
    "in one hour, from the date, hour, and weather. AI semester project — "
    "Abdul Rafay Awan (72427) & Abdullah Ali Awan (72870), "
    "Riphah International University."
)

model = get_model()
summary = get_summary()

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("Scenario")
    st.button("Load example scenario", on_click=load_example)
    col_date, col_hour = st.columns(2)
    col_date.date_input("Date", key="date")
    col_hour.number_input("Hour (0–23)", min_value=0, max_value=23, step=1, key="hour")

    cols = st.columns(2)
    for i, (field, label, step) in enumerate(FIELDS):
        lower, upper = LIMITS[field]
        cols[i % 2].number_input(label, min_value=float(lower),
                                 max_value=float(upper), step=step, key=field)

    col_op, col_hol = st.columns(2)
    col_op.selectbox("Service operating?", ["Yes", "No"], key="operating")
    col_hol.selectbox("Holiday?", ["No Holiday", "Holiday"], key="holiday")

    if st.button("Estimate hourly rentals", type="primary"):
        payload = {
            "date": st.session_state["date"].isoformat(),
            "hour": str(st.session_state["hour"]),
            "operating": st.session_state["operating"],
            "holiday": st.session_state["holiday"],
            **{field: str(st.session_state[field]) for field, _, _ in FIELDS},
        }
        try:
            frame = validate(payload)
            result = round(float(predict(model, frame)[0]))
            st.metric("Estimated rentals this hour", f"{result:,}")
            if payload["operating"] == "No":
                st.info("Closed service returns exactly 0 — an explicit rule, "
                        "not a model guess.")
            for field, (lower, upper) in summary["training_weather_ranges"].items():
                if not lower <= frame[field].iloc[0] <= upper:
                    st.warning(
                        f"{field.replace('_', ' ').title()} is outside the "
                        f"training range ({lower:g}–{upper:g}).")
        except (ValueError, KeyError, OverflowError) as exc:
            st.error(str(exc))

with right:
    st.subheader("Measured performance")
    st.caption("MAE / RMSE in rentals per hour, lower is better. "
               "Random Forest was selected on validation MAE before the "
               "test set was used.")
    rows = []
    for name, scores in summary["models"].items():
        rows.append({
            "Model": name + (" ★" if name == summary["selected"] else ""),
            "Validation MAE": round(scores["validation"]["mae"], 1),
            "Validation RMSE": round(scores["validation"]["rmse"], 1),
            "Test MAE": round(scores["test"]["mae"], 1),
            "Test RMSE": round(scores["test"]["rmse"], 1),
        })
    st.dataframe(rows, hide_index=True, width="stretch")
    st.caption(
        "Honest limitation: training contains no autumn and the test "
        "period is autumn-only, so the test score is for autumn 2018, "
        "not a general accuracy claim. This is a scenario estimator "
        "trained on Seoul data — not a live forecast, and not valid for "
        "Pakistani cities without local data."
    )
