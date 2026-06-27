#!/usr/bin/env python3
"""
clean_data.py
Clean and preprocess the raw China-UK flight dataset.

Steps:
  1. Load raw CSV
  2. Check and report missing values
  3. Validate data types and ranges
  4. Remove outliers (IQR method on price)
  5. Add derived features (price_per_hour, season_peak)
  6. Save cleaned dataset
  7. Generate data quality report
"""

import pandas as pd
import numpy as np
import json


def load_raw(path="data/raw/china_uk_flights_raw.csv"):
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} records from {path}")
    return df


def report_missing(df):
    missing = df.isnull().sum()
    missing_pct = (missing / len(df) * 100).round(2)
    report = pd.DataFrame({"missing_count": missing, "missing_pct": missing_pct})
    report = report[report["missing_count"] > 0]
    if len(report) > 0:
        print("\nMissing values detected:")
        print(report.to_string())
    else:
        print("\nNo missing values found.")
    return report


def validate_types(df):
    issues = []

    # price_cny should be positive
    if (df["price_cny"] <= 0).any():
        issues.append("Negative/zero prices found")

    # days_before_departure should be between 1 and 365
    if (df["days_before_departure"] < 1).any() or (df["days_before_departure"] > 365).any():
        issues.append("days_before_departure out of valid range [1,365]")

    # departure_hour should be 0-23
    if (df["departure_hour"] < 0).any() or (df["departure_hour"] > 23).any():
        issues.append("departure_hour out of valid range [0,23]")

    # flight_duration should be positive and reasonable
    if (df["flight_duration_hours"] <= 5).any():
        issues.append("Unrealistically short flight durations (< 5h)")
    if (df["flight_duration_hours"] > 30).any():
        issues.append("Unrealistically long flight durations (> 30h)")

    # is_direct should be boolean
    if not df["is_direct"].isin([True, False]).all():
        issues.append("is_direct has non-boolean values")

    if issues:
        print(f"\nValidation issues ({len(issues)}):")
        for issue in issues:
            print(f"  - {issue}")
    else:
        print("\nAll type/range validations passed.")
    return issues


def remove_outliers(df):
    """Remove price outliers using IQR method."""
    Q1 = df["price_cny"].quantile(0.25)
    Q3 = df["price_cny"].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    before = len(df)
    df_clean = df[(df["price_cny"] >= lower) & (df["price_cny"] <= upper)]
    removed = before - len(df_clean)
    print(f"\nOutlier removal (IQR): removed {removed} records ({removed/before*100:.1f}%)")
    return df_clean, {"before": int(before), "removed": int(removed), "lower": round(lower, 2), "upper": round(upper, 2)}


def add_features(df):
    """Add derived features for analysis."""
    df = df.copy()

    # Price per hour of travel
    df["price_per_hour"] = (df["price_cny"] / df["flight_duration_hours"]).round(2)

    # Peak season flag
    peak_months = [6, 7, 8]  # June, July, August
    df["is_peak_season"] = df["departure_month_num"].isin(peak_months)

    # Booking window bucket
    def bucket(d):
        if d <= 3: return "0-3 days"
        elif d <= 7: return "4-7 days"
        elif d <= 14: return "1-2 weeks"
        elif d <= 30: return "2-4 weeks"
        elif d <= 60: return "1-2 months"
        elif d <= 90: return "2-3 months"
        else: return "3+ months"
    df["booking_window"] = df["days_before_departure"].apply(bucket)

    # Time of day label
    def time_label(h):
        if 0 <= h <= 5: return "Red-eye (00-06)"
        elif 6 <= h <= 11: return "Morning (06-12)"
        elif 12 <= h <= 17: return "Afternoon (12-18)"
        else: return "Evening (18-24)"
    df["time_of_day"] = df["departure_hour"].apply(time_label)

    # Route label
    df["route"] = df["origin_code"] + " -> " + df["dest_code"]

    # Month short name
    month_abbr = {
        1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
        7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec"
    }
    df["month_short"] = df["departure_month_num"].map(month_abbr)

    print(f"Added derived features: price_per_hour, is_peak_season, booking_window, time_of_day, route")
    return df


if __name__ == "__main__":
    print("=" * 60)
    print("China-UK Flight Data: Cleaning Pipeline")
    print("=" * 60)

    df = load_raw()

    print(f"\nDataset shape: {df.shape}")
    print(f"Columns ({len(df.columns)}): {', '.join(df.columns)}")

    missing = report_missing(df)
    issues = validate_types(df)
    df_clean, outlier_info = remove_outliers(df)
    df_clean = add_features(df_clean)

    # Save cleaned data
    out_path = "data/processed/china_uk_flights_clean.csv"
    df_clean.to_csv(out_path, index=False)
    print(f"\nSaved cleaned dataset ({len(df_clean):,} records) to {out_path}")

    # Summary statistics
    print(f"\n── Final dataset summary ──")
    print(f"Records: {len(df_clean):,}")
    print(f"Price range: {df_clean['price_cny'].min():.0f} - {df_clean['price_cny'].max():.0f} CNY")
    print(f"Mean price: {df_clean['price_cny'].mean():.0f} CNY")
    print(f"Median price: {df_clean['price_cny'].median():.0f} CNY")
    print(f"Std price: {df_clean['price_cny'].std():.0f} CNY")
    print(f"Duration range: {df_clean['flight_duration_hours'].min():.1f} - {df_clean['flight_duration_hours'].max():.1f}h")
    print(f"Origins: {df_clean['origin_city'].nunique()} cities | Destinations: {df_clean['dest_city'].nunique()} cities")
    print(f"Airlines: {df_clean['airline'].nunique()}")

    # Save quality report
    report = {
        "total_records_raw": int(len(df)),
        "total_records_clean": int(len(df_clean)),
        "removed_count": outlier_info["removed"],
        "removed_pct": round(outlier_info["removed"] / len(df) * 100, 2),
        "price_iqr_bounds": {"lower": outlier_info["lower"], "upper": outlier_info["upper"]},
        "missing_values": missing.to_dict() if len(missing) > 0 else {},
    }
    with open("data/processed/cleaning_report.json", "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nCleaning report saved to data/processed/cleaning_report.json")
    print("Done.")
