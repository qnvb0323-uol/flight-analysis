#!/usr/bin/env python3
"""
analyze.py
Statistical analysis of China-UK flight pricing data.

Generates quantitative insights for each research question:
  1. Airline price comparison
  2. Departure time vs price
  3. Booking window optimization
  4. Direct vs connecting cost-benefit
  5. Destination/monthly price trends
  6. Directional asymmetry
"""

import pandas as pd
import numpy as np
import json


def load_clean(path="data/processed/china_uk_flights_clean.csv"):
    df = pd.read_csv(path)
    print(f"Loaded {len(df):,} clean records")
    return df


def airline_analysis(df):
    """Compare prices across airlines."""
    result = df.groupby(["airline", "airline_code"]).agg(
        mean_price=("price_cny", "mean"),
        median_price=("price_cny", "median"),
        std_price=("price_cny", "std"),
        min_price=("price_cny", "min"),
        max_price=("price_cny", "max"),
        count=("flight_id", "count"),
        avg_duration=("flight_duration_hours", "mean"),
        pct_direct=("is_direct", lambda x: x.mean() * 100),
    ).reset_index()
    result = result.sort_values("mean_price")
    return result


def departure_time_analysis(df):
    """Analyze price by time of day."""
    result = df.groupby("time_of_day").agg(
        mean_price=("price_cny", "mean"),
        median_price=("price_cny", "median"),
        count=("flight_id", "count"),
    ).reset_index()

    hourly = df.groupby("departure_hour").agg(
        mean_price=("price_cny", "mean"),
        count=("flight_id", "count"),
    ).reset_index()
    return result, hourly


def booking_window_analysis(df):
    """Find optimal booking window."""
    result = df.groupby("booking_window").agg(
        mean_price=("price_cny", "mean"),
        median_price=("price_cny", "median"),
        std_price=("price_cny", "std"),
        count=("flight_id", "count"),
    ).reset_index()

    # Order booking windows
    order = ["0-3 days", "4-7 days", "1-2 weeks", "2-4 weeks", "1-2 months", "2-3 months", "3+ months"]
    result["order"] = result["booking_window"].map({w: i for i, w in enumerate(order)})
    result = result.sort_values("order").drop("order", axis=1)

    return result


def direct_vs_connecting(df):
    """Compare direct vs connecting flights."""
    result = df.groupby(["is_direct", "direction"]).agg(
        mean_price=("price_cny", "mean"),
        median_price=("price_cny", "median"),
        std_price=("price_cny", "std"),
        mean_duration=("flight_duration_hours", "mean"),
        count=("flight_id", "count"),
    ).round(2).reset_index()

    return result


def monthly_trends(df):
    """Analyze price by month and season."""
    monthly = df.groupby(["departure_month_num", "departure_month"]).agg(
        mean_price=("price_cny", "mean"),
        median_price=("price_cny", "median"),
        count=("flight_id", "count"),
    ).round(2).reset_index().sort_values("departure_month_num")

    seasonal = df.groupby("departure_season").agg(
        mean_price=("price_cny", "mean"),
        count=("flight_id", "count"),
    ).round(2).reset_index()

    return monthly, seasonal


def route_analysis(df):
    """Compare prices by route."""
    result = df.groupby("route").agg(
        mean_price=("price_cny", "mean"),
        median_price=("price_cny", "median"),
        std_price=("price_cny", "std"),
        count=("flight_id", "count"),
        mean_duration=("flight_duration_hours", "mean"),
        pct_direct=("is_direct", lambda x: x.mean() * 100),
    ).round(2).reset_index().sort_values("mean_price")
    return result


def day_of_week_analysis(df):
    """Analyze price by day of week."""
    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    result = df.groupby("departure_day_of_week").agg(
        mean_price=("price_cny", "mean"),
        median_price=("price_cny", "median"),
        count=("flight_id", "count"),
    ).round(2).reset_index()
    result["order"] = result["departure_day_of_week"].map({d: i for i, d in enumerate(dow_order)})
    result = result.sort_values("order").drop("order", axis=1)
    return result


if __name__ == "__main__":
    df = load_clean()

    analyses = {
        "airline_comparison": airline_analysis(df).to_dict("records"),
        "departure_time": departure_time_analysis(df)[0].to_dict("records"),
        "departure_time_hourly": departure_time_analysis(df)[1].to_dict("records"),
        "booking_window": booking_window_analysis(df).to_dict("records"),
        "direct_vs_connecting": direct_vs_connecting(df).to_dict("records"),
        "monthly_trends": monthly_trends(df)[0].to_dict("records"),
        "seasonal_trends": monthly_trends(df)[1].to_dict("records"),
        "route_comparison": route_analysis(df).to_dict("records"),
        "day_of_week": day_of_week_analysis(df).to_dict("records"),
    }

    with open("outputs/analysis_results.json", "w") as f:
        json.dump(analyses, f, indent=2)
    print("Analysis saved to outputs/analysis_results.json")

    # Print key findings
    print("\n" + "=" * 60)
    print("KEY FINDINGS")
    print("=" * 60)

    al = analyses["airline_comparison"]
    print(f"\n1. Cheapest airline: {al[0]['airline']} ({al[0]['mean_price']:.0f} CNY avg)")
    print(f"   Most expensive airline: {al[-1]['airline']} ({al[-1]['mean_price']:.0f} CNY avg)")

    bw = analyses["booking_window"]
    best = min(bw, key=lambda x: x["mean_price"])
    worst = max(bw, key=lambda x: x["mean_price"])
    print(f"\n2. Best booking window: {best['booking_window']} ({best['mean_price']:.0f} CNY avg)")
    print(f"   Worst booking window: {worst['booking_window']} ({worst['mean_price']:.0f} CNY avg)")

    dc = analyses["direct_vs_connecting"]
    direct = [d for d in dc if d["is_direct"]]
    conn = [c for c in dc if not c["is_direct"]]
    if direct:
        print(f"\n3. Direct flights avg: {direct[0]['mean_price']:.0f} CNY ({direct[0]['mean_duration']:.1f}h)")
    if conn:
        print(f"   Connecting flights avg: {conn[0]['mean_price']:.0f} CNY ({conn[0]['mean_duration']:.1f}h)")
        print(f"   Savings: {direct[0]['mean_price'] - conn[0]['mean_price']:.0f} CNY ({(1 - conn[0]['mean_price']/direct[0]['mean_price'])*100:.0f}%)")

    seasons = analyses["seasonal_trends"]
    peak = max(seasons, key=lambda x: x["mean_price"])
    off = min(seasons, key=lambda x: x["mean_price"])
    print(f"\n4. Peak season: {peak['departure_season']} ({peak['mean_price']:.0f} CNY avg)")
    print(f"   Off-peak season: {off['departure_season']} ({off['mean_price']:.0f} CNY avg)")
    print(f"   Seasonal premium: {(peak['mean_price']/off['mean_price']-1)*100:.0f}%")

    dow = analyses["day_of_week"]
    best_dow = min(dow, key=lambda x: x["mean_price"])
    worst_dow = max(dow, key=lambda x: x["mean_price"])
    print(f"\n5. Cheapest day: {best_dow['departure_day_of_week']} ({best_dow['mean_price']:.0f} CNY)")
    print(f"   Most expensive day: {worst_dow['departure_day_of_week']} ({worst_dow['mean_price']:.0f} CNY)")

    print("\nAnalysis complete.")
