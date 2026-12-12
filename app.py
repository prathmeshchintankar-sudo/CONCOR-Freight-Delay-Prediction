
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

st.set_page_config(
    page_title="CONCOR Freight Delay Prediction",
    page_icon="🚆",
    layout="wide"
)

st.title("Railway Freight Shipment Delay Prediction")
st.subheader("CONCOR - Simulated Case Study")

st.write("M.Tech Railway Engineering - GSV")

# Load trained machine learning model
@st.cache_resource
def load_model():
    return joblib.load(
        Path(__file__).parent / "railway_delay_model.pkl"
    )

model = load_model()

# Obtain categorical values from trained model
preprocessor = model.named_steps["preprocessing"]

encoder = (
    preprocessor.named_transformers_["cat"]
    .named_steps["encoder"]
)

cat_columns = next(
    columns
    for name, transformer, columns
    in preprocessor.transformers_
    if name == "cat"
)

categories = dict(zip(
    cat_columns,
    encoder.categories_
))

st.header("Enter Shipment Details")

col1, col2 = st.columns(2)

with col1:

    route = st.selectbox(
        "Railway Route",
        categories["route"]
    )

    cargo = st.selectbox(
        "Cargo Type",
        categories["cargo_type"]
    )

    distance = st.number_input(
        "Distance (km)",
        min_value=1,
        value=1450
    )

    weight = st.number_input(
        "Cargo Weight (Tonnes)",
        min_value=1.0,
        value=1800.0
    )

    transit = st.number_input(
        "Planned Transit Hours",
        min_value=1.0,
        value=48.0
    )

with col2:

    weather = st.selectbox(
        "Weather Forecast",
        categories["weather_forecast"]
    )

    congestion = st.selectbox(
        "Expected Congestion",
        categories["expected_congestion"]
    )

    locomotive = st.selectbox(
        "Locomotive Condition",
        categories["locomotive_condition"]
    )

    loading = st.number_input(
        "Estimated Loading Hours",
        min_value=0.0,
        value=4.0
    )

    reliability = st.slider(
        "Carrier Reliability (%)",
        0, 100, 85
    )

# Prepare input data
data = pd.DataFrame({
    "route": [route],
    "cargo_type": [cargo],
    "distance_km": [distance],
    "cargo_weight_tonnes": [weight],
    "weather_forecast": [weather],
    "expected_congestion": [congestion],
    "locomotive_condition": [locomotive],
    "estimated_loading_hours": [loading],
    "historical_carrier_reliability_pct": [reliability],
    "planned_transit_hours": [transit]
})

data = data[model.feature_names_in_]

# Predict shipment delay
if st.button("Predict Shipment Delay"):

    prediction = model.predict(data)[0]

    positive_index = list(model.classes_).index(1)

    probability = model.predict_proba(
        data
    )[0][positive_index]

    st.header("Prediction Results")

    st.metric(
        "Estimated Delay Probability",
        f"{probability * 100:.2f}%"
    )

    st.progress(float(probability))

    if prediction == 1:

        st.error(
            "Shipment likely to be delayed "
            "by more than 120 minutes."
        )

        st.subheader("Recommended Management Action")

        st.warning(
            "Review route congestion, locomotive "
            "condition and loading arrangements."
        )

        st.write(
            "Inform the logistics manager and "
            "consider contingency measures."
        )

    else:

        st.success(
            "Shipment likely to remain within "
            "the 120-minute delay threshold."
        )

        st.subheader("Recommended Management Action")

        st.write(
            "Proceed with the planned shipment "
            "subject to routine monitoring."
        )

    st.subheader("Shipment Input Summary")

    st.dataframe(data)

st.divider()

st.caption(
    "Academic proof of concept using synthetic data. "
    "Not an official CONCOR application."
)

