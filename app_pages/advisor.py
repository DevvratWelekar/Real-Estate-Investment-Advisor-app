import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from src.pipeline import (
    CLASSIFIER_FEATURE_COLUMNS,
    DEFAULT_GROWTH_RATE,
    REGRESSION_FEATURE_COLUMNS,
    forecast_for_growth_scenario,
    load_and_clean_data,
    make_feature_frame,
)
from src.ui import money_lakhs

ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = ROOT / "models"
data = st.session_state["estate_data"]

st.title("Investment advisor")
st.caption(
    "Use the assessment as a screening signal, not as a guarantee of returns."
)

classifier_path = MODEL_DIR / "classifier.joblib"
regressor_path = MODEL_DIR / "regressor.joblib"
if not classifier_path.is_file() or not regressor_path.is_file():
    st.warning(
        "Trained models are missing. Run `python train.py` and refresh the app."
    )
    st.stop()


@st.cache_resource
def load_advisor_models():
    classifier = joblib.load(classifier_path)
    regressor = joblib.load(regressor_path)
    benchmarks = json.loads(
        (MODEL_DIR / "benchmarks.json").read_text(encoding="utf-8")
    )
    return classifier, regressor, benchmarks


classifier, regressor, benchmarks = load_advisor_models()
cities = sorted(data["City"].dropna().astype(str).unique())
states = sorted(data["State"].dropna().astype(str).unique())
property_types = sorted(data["Property_Type"].dropna().astype(str).unique())

with st.form("property-assessment"):
    st.subheader("Property details")
    col1, col2, col3 = st.columns(3)
    with col1:
        city = st.selectbox("City", cities)
        state = st.selectbox("State", states)
        locality = st.text_input("Locality", "Unknown")
        property_type = st.selectbox("Property type", property_types)
        bhk = st.number_input("BHK", min_value=1, max_value=20, value=2)
        size = st.number_input(
            "Area",
            min_value=100,
            max_value=100_000,
            value=1000,
            step=50,
            help="In square feet",
        )
    with col2:
        price = st.number_input(
            "Asking price",
            min_value=1.0,
            value=100.0,
            format="%.2f",
            help="In lakhs",
        )
        year_built = st.number_input(
            "Year built",
            min_value=1800,
            max_value=pd.Timestamp.now().year,
            value=min(2015, pd.Timestamp.now().year),
        )
        furnished = st.selectbox(
            "Furnishing",
            ["Unfurnished", "Semi-furnished", "Furnished", "Unknown"],
        )
        floor = st.number_input("Floor", min_value=0, max_value=200, value=1)
        total_floors = st.number_input(
            "Total floors",
            min_value=1,
            max_value=200,
            value=10,
        )
        transport = st.selectbox(
            "Public transport",
            ["High", "Medium", "Low", "Unknown"],
        )
    with col3:
        schools = st.number_input("Nearby schools", min_value=0, value=2)
        hospitals = st.number_input("Nearby hospitals", min_value=0, value=1)
        parking = st.selectbox("Parking", ["No", "Yes"])
        security = st.selectbox("Security", ["Yes", "No", "Unknown"])
        amenities = st.text_input(
            "Amenities",
            "Gym, Garden",
            help="Separate amenities with commas",
        )
        facing = st.selectbox(
            "Facing",
            ["North", "South", "East", "West", "Unknown"],
        )
        owner = st.selectbox(
            "Owner type",
            ["Owner", "Builder", "Broker", "Unknown"],
        )
        availability = st.selectbox(
            "Availability",
            ["Ready_to_Move", "Under_Construction", "Unknown"],
        )

    annual_rate = st.slider(
        "Annual appreciation scenario",
        min_value=0.0,
        max_value=20.0,
        value=DEFAULT_GROWTH_RATE * 100,
        step=0.5,
        format="%.1f%%",
    )
    submitted = st.form_submit_button(
        "Assess property",
        type="primary",
        icon=":material/trending_up:",
        width="stretch",
    )

if submitted:
    if floor > total_floors:
        st.error("Floor cannot exceed the building's total floors.")
    else:
        raw = pd.DataFrame(
            [
                {
                    "State": state,
                    "City": city,
                    "Locality": locality,
                    "Property_Type": property_type,
                    "BHK": int(bhk),
                    "Size_in_SqFt": int(size),
                    "Price_in_Lakhs": float(price),
                    "Year_Built": int(year_built),
                    "Furnished_Status": furnished,
                    "Floor_No": int(floor),
                    "Total_Floors": int(total_floors),
                    "Nearby_Schools": int(schools),
                    "Nearby_Hospitals": int(hospitals),
                    "Public_Transport_Accessibility": transport,
                    "Parking_Space": parking,
                    "Security": security,
                    "Amenities": amenities,
                    "Facing": facing,
                    "Owner_Type": owner,
                    "Availability_Status": availability,
                }
            ]
        )
        clean, _ = load_and_clean_data(raw)
        features = make_feature_frame(clean, benchmarks)
        probability = float(
            classifier.predict_proba(
                features[CLASSIFIER_FEATURE_COLUMNS]
            )[0, 1]
        )
        baseline_forecast = float(
            regressor.predict(features[REGRESSION_FEATURE_COLUMNS])[0]
        )
        forecast = forecast_for_growth_scenario(
            baseline_forecast,
            annual_rate / 100,
        )
        benchmark = float(
            benchmarks["city_property_type"].get(city, {}).get(property_type)
            or benchmarks.get("city", {}).get(city)
            or benchmarks["overall"]
        )
        current_rate = float(price) / int(size)
        relative = current_rate / max(benchmark, 1e-9)
        proxy_result = probability >= 0.5

        st.subheader("Assessment")
        left, middle, right = st.columns(3)
        left.metric(
            "Investment proxy",
            "Good investment" if proxy_result else "Needs caution",
            f"{probability:.0%} model probability",
            border=True,
        )
        middle.metric(
            "Current asking price",
            money_lakhs(float(price)),
            border=True,
        )
        right.metric(
            "Estimated value in 5 years",
            money_lakhs(forecast),
            f"{annual_rate:.1f}% annual scenario",
            border=True,
        )

        with st.container(border=True):
            st.markdown("**Market benchmark**")
            st.write(
                f"This listing is **{relative:.2f}x** the median benchmark "
                f"for {city} / {property_type} "
                f"(₹{benchmark:.4f} lakh per sq ft)."
            )
            st.progress(
                min(relative, 2.0) / 2.0,
                text=f"Relative price index: {relative:.2f}",
            )
            st.caption(
                "A lower relative index indicates a listing closer to or below "
                "the local property-type median."
            )

        with st.expander("How to interpret this assessment"):
            st.write(
                "The classifier estimates agreement with a dataset-defined proxy: "
                "price per sq ft at or below the city/property-type median. "
                "The regression target is formula-derived from the asking price "
                "and does not use historical sales or observed future values."
            )
