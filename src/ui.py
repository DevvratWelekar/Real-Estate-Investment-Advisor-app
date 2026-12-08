"""Shared presentation helpers for the Estate IQ app."""

from __future__ import annotations

import pandas as pd


def money_lakhs(value: float) -> str:
    return f"₹{value:,.2f} lakh"


def data_quality_caption(cleaning: dict[str, int]) -> str:
    return (
        f"{cleaning['rows_cleaned']:,.0f} usable listings · "
        f"{cleaning['duplicates_removed']:,.0f} duplicates removed · "
        f"{cleaning['invalid_rows_removed']:,.0f} invalid rows removed"
    )


def safe_median(data: pd.DataFrame, column: str) -> float | None:
    if data.empty:
        return None
    value = data[column].median()
    return float(value) if pd.notna(value) else None
