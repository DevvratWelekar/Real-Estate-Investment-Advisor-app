import plotly.express as px
import streamlit as st

from src.ui import data_quality_caption, money_lakhs, safe_median

data = st.session_state["estate_filtered"]
cleaning = st.session_state["estate_cleaning"]

st.title("Market overview")
st.caption(data_quality_caption(cleaning))

median_price = safe_median(data, "Price_in_Lakhs")
median_area = safe_median(data, "Size_in_SqFt")
median_price_per_sqft = safe_median(data, "Price_per_SqFt")

with st.container(horizontal=True):
    st.metric(
        "Listings in view",
        f"{len(data):,}",
        border=True,
        help="Number of listings matching the sidebar filters.",
    )
    st.metric(
        "Median asking price",
        money_lakhs(median_price) if median_price is not None else "—",
        border=True,
    )
    st.metric(
        "Median area",
        f"{median_area:,.0f} sq ft" if median_area is not None else "—",
        border=True,
    )
    st.metric(
        "Median price / sq ft",
        f"₹{median_price_per_sqft:.4f} lakh"
        if median_price_per_sqft is not None
        else "—",
        border=True,
    )

if data.empty:
    st.warning("No listings match the current filters.")
    st.stop()

price_tab, location_tab, data_tab = st.tabs(
    ["Price & area", "Locations", "Listing data"]
)

with price_tab:
    left, right = st.columns(2)
    with left:
        figure = px.histogram(
            data,
            x="Price_in_Lakhs",
            nbins=45,
            title="Asking price distribution",
            labels={"Price_in_Lakhs": "Price (₹ lakh)"},
        )
        st.plotly_chart(figure, width="stretch")
    with right:
        figure = px.histogram(
            data,
            x="Size_in_SqFt",
            nbins=45,
            title="Property area distribution",
            labels={"Size_in_SqFt": "Area (sq ft)"},
        )
        st.plotly_chart(figure, width="stretch")

    figure = px.scatter(
        data.sample(min(10_000, len(data)), random_state=42),
        x="Size_in_SqFt",
        y="Price_in_Lakhs",
        color="Property_Type",
        opacity=0.55,
        title="Area vs asking price",
        labels={
            "Size_in_SqFt": "Area (sq ft)",
            "Price_in_Lakhs": "Price (₹ lakh)",
        },
    )
    st.plotly_chart(figure, width="stretch")

    left, right = st.columns(2)
    with left:
        sample = data.sample(min(30_000, len(data)), random_state=42)
        figure = px.box(
            sample,
            x="Property_Type",
            y="Price_per_SqFt",
            title="Price per sq ft by property type",
            labels={
                "Property_Type": "Property type",
                "Price_per_SqFt": "₹ lakh per sq ft",
            },
        )
        st.plotly_chart(figure, width="stretch")
    with right:
        furnishing = (
            data.groupby("Furnished_Status", as_index=False)
            .agg(MedianPrice=("Price_in_Lakhs", "median"))
            .sort_values("MedianPrice", ascending=False)
        )
        figure = px.bar(
            furnishing,
            x="Furnished_Status",
            y="MedianPrice",
            title="Median price by furnishing",
            labels={"MedianPrice": "Median price (₹ lakh)"},
        )
        st.plotly_chart(figure, width="stretch")

with location_tab:
    left, right = st.columns(2)
    city_prices = (
        data.groupby("City", as_index=False)
        .agg(AveragePrice=("Price_in_Lakhs", "mean"))
        .sort_values("AveragePrice", ascending=False)
        .head(20)
    )
    state_rates = (
        data.groupby("State", as_index=False)
        .agg(MedianRate=("Price_per_SqFt", "median"))
        .sort_values("MedianRate", ascending=False)
        .head(20)
    )
    with left:
        figure = px.bar(
            city_prices,
            x="AveragePrice",
            y="City",
            orientation="h",
            title="Average price by city",
            labels={"AveragePrice": "Average price (₹ lakh)"},
        ).update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(figure, width="stretch")
    with right:
        figure = px.bar(
            state_rates,
            x="MedianRate",
            y="State",
            orientation="h",
            title="Median price per sq ft by state",
            labels={"MedianRate": "₹ lakh per sq ft"},
        ).update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(figure, width="stretch")

    localities = (
        data.groupby(["City", "Locality"], as_index=False)
        .agg(
            MedianPrice=("Price_in_Lakhs", "median"),
            MedianRate=("Price_per_SqFt", "median"),
        )
        .sort_values("MedianPrice", ascending=False)
        .head(10)
    )
    st.subheader("Highest median-price localities")
    st.dataframe(
        localities,
        width="stretch",
        hide_index=True,
        column_config={
            "MedianPrice": st.column_config.NumberColumn(
                "Median price", format="₹%.2f lakh"
            ),
            "MedianRate": st.column_config.NumberColumn(
                "Median rate", format="₹%.4f lakh/sq ft"
            ),
        },
    )
    st.caption(
        "The dataset has no listing dates or historical transactions, so it "
        "cannot provide verified historical or future price trends."
    )

with data_tab:
    st.caption(
        "Duplicate, invalid, and unusable rows are removed during cleaning."
    )
    st.dataframe(data, width="stretch", hide_index=True, height=560)
    st.download_button(
        "Download filtered CSV",
        data=data.to_csv(index=False).encode("utf-8"),
        file_name="estate_iq_filtered_listings.csv",
        mime="text/csv",
        icon=":material/download:",
        width="stretch",
    )
