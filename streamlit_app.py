"""Estate IQ Streamlit application entry point."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from src.pipeline import load_and_clean_data

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "india_housing_prices.csv"


st.set_page_config(
    page_title="Estate IQ",
    page_icon=":material/real_estate_agent:",
    layout="wide",
)


@st.cache_data(show_spinner="Loading market data...")
def load_market_data(path: str) -> tuple[pd.DataFrame, dict[str, int]]:
    return load_and_clean_data(path)


with st.sidebar:
    st.markdown("## Estate IQ")
    st.caption("Real estate investment intelligence")

    uploaded = st.file_uploader(
        "Data source",
        type=["csv"],
        help="Upload a housing CSV to replace the bundled dataset.",
    )

    st.markdown("---")

if uploaded is not None:
    try:
        data, cleaning = load_and_clean_data(uploaded)
    except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as error:
        st.error(f"Could not load uploaded CSV: {error}")
        st.stop()
else:
    if not DATA_PATH.is_file():
        st.error(f"Dataset not found: {DATA_PATH}")
        st.stop()
    data, cleaning = load_market_data(str(DATA_PATH))

cities = sorted(data["City"].dropna().astype(str).unique())
property_types = sorted(data["Property_Type"].dropna().astype(str).unique())

with st.sidebar:
    st.subheader("Market filters")
    selected_cities = st.multiselect(
        "Cities",
        cities,
        default=cities,
        placeholder="Choose cities",
    )
    selected_types = st.multiselect(
        "Property types",
        property_types,
        default=property_types,
        placeholder="Choose property types",
    )
    min_area, max_area = int(data["Size_in_SqFt"].min()), int(
        data["Size_in_SqFt"].max()
    )
    area_range = st.slider(
        "Area range",
        min_value=min_area,
        max_value=max_area,
        value=(min_area, max_area),
        format="%d sq ft",
    )
    min_price, max_price = float(data["Price_in_Lakhs"].min()), float(
        data["Price_in_Lakhs"].max()
    )
    price_range = st.slider(
        "Price range",
        min_value=min_price,
        max_value=max_price,
        value=(min_price, max_price),
        format="₹%.0f lakh",
    )

filtered = data[
    data["City"].isin(selected_cities)
    & data["Property_Type"].isin(selected_types)
    & data["Size_in_SqFt"].between(*area_range)
    & data["Price_in_Lakhs"].between(*price_range)
].copy()

st.session_state["estate_data"] = data
st.session_state["estate_filtered"] = filtered
st.session_state["estate_cleaning"] = cleaning

overview = st.Page(
    "app_pages/overview.py",
    title="Market overview",
    icon=":material/analytics:",
    default=True,
)
advisor = st.Page(
    "app_pages/advisor.py",
    title="Investment advisor",
    icon=":material/real_estate_agent:",
)
models = st.Page(
    "app_pages/models.py",
    title="Model insights",
    icon=":material/monitoring:",
)

navigation = st.navigation(
    [overview, advisor, models],
    position="sidebar",
)
navigation.run()
