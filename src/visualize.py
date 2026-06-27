#!/usr/bin/env python3
"""
visualize.py
Generate publication-quality charts for China-UK flight price analysis.

Produces 8 charts:
  1. Airline price comparison (bar + box)
  2. Booking window vs price (bar)
  3. Direct vs connecting price comparison (grouped bar)
  4. Monthly price trends (line)
  5. Departure time vs price (bar + scatter)
  6. Day of week price comparison (bar)
  7. Route comparison (horizontal bar)
  8. Price heatmap (month x airline)
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import json
import os

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.labelsize": 12,
    "figure.figsize": (12, 6),
    "font.family": "sans-serif",
})

# Colors
PALETTE = sns.color_palette("Blues_r", 8) + sns.color_palette("Oranges", 8) + sns.color_palette("Greens", 8)
DIRECT_COLOR = "#2E86AB"
CONNECT_COLOR = "#A23B72"
PEAK_COLOR = "#E9724C"
OFFPEAK_COLOR = "#6AB0B2"


def load_data(path="data/processed/china_uk_flights_clean.csv"):
    return pd.read_csv(path)


def load_results(path="outputs/analysis_results.json"):
    with open(path) as f:
        return json.load(f)


def save_fig(fig, name):
    path = f"outputs/figures/{name}"
    fig.savefig(path, bbox_inches="tight", dpi=150)
    print(f"  Saved: {path}")
    plt.close(fig)


# ── Chart 1: Airline Price Comparison ────────────────────────────────

def chart_airline_prices(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Bar chart
    order = df.groupby("airline")["price_cny"].mean().sort_values().index
    sns.barplot(data=df, x="airline", y="price_cny", order=order,
                palette="viridis", ax=ax1, ci=None)
    ax1.set_title("Average Price by Airline")
    ax1.set_xlabel("Airline")
    ax1.set_ylabel("Average Price (CNY)")
    ax1.tick_params(axis="x", rotation=45)

    # Box plot (top 8)
    top8 = df.groupby("airline")["price_cny"].mean().sort_values().head(8).index
    df_top8 = df[df["airline"].isin(top8)]
    sns.boxplot(data=df_top8, x="airline", y="price_cny", order=top8,
                palette="viridis", ax=ax2)
    ax2.set_title("Price Distribution - Top 8 Airlines")
    ax2.set_xlabel("Airline")
    ax2.set_ylabel("Price (CNY)")
    ax2.tick_params(axis="x", rotation=45)

    fig.suptitle("Airline Price Comparison — China to UK Routes", fontsize=16, y=1.02)
    fig.tight_layout()
    return fig


# ── Chart 2: Booking Window ──────────────────────────────────────────

def chart_booking_window(df):
    fig, ax = plt.subplots(figsize=(12, 6))

    order = ["0-3 days", "4-7 days", "1-2 weeks", "2-4 weeks",
             "1-2 months", "2-3 months", "3+ months"]
    df["bw_ordered"] = pd.Categorical(df["booking_window"], categories=order, ordered=True)

    sns.barplot(data=df, x="bw_ordered", y="price_cny", palette="RdYlGn_r", ax=ax, ci=None)
    ax.set_title("Average Price by Booking Window")
    ax.set_xlabel("Booking Window (before departure)")
    ax.set_ylabel("Average Price (CNY)")

    # Annotate sweet spot
    sweet_mean = df[df["booking_window"] == "1-2 months"]["price_cny"].mean()
    ax.annotate(f"Sweet spot: {sweet_mean:.0f} CNY",
                xy=(4, sweet_mean), xytext=(4, sweet_mean + 800),
                fontsize=12, fontweight="bold", color="green",
                ha="center",
                arrowprops=dict(arrowstyle="->", color="green"))

    fig.tight_layout()
    return fig


# ── Chart 3: Direct vs Connecting ────────────────────────────────────

def chart_direct_vs_connecting(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Price comparison
    sns.barplot(data=df, x="is_direct", y="price_cny", ax=ax1,
                palette=[DIRECT_COLOR, CONNECT_COLOR], ci=None)
    ax1.set_xticklabels(["Connecting", "Direct"])
    ax1.set_title("Direct vs Connecting Flights: Price")
    ax1.set_ylabel("Average Price (CNY)")

    # Duration comparison
    sns.barplot(data=df, x="is_direct", y="flight_duration_hours", ax=ax2,
                palette=[DIRECT_COLOR, CONNECT_COLOR], ci=None)
    ax2.set_xticklabels(["Connecting", "Direct"])
    ax2.set_title("Direct vs Connecting Flights: Duration")
    ax2.set_ylabel("Average Duration (hours)")

    fig.suptitle("Direct vs Connecting: Cost-Benefit Analysis", fontsize=16, y=1.02)
    fig.tight_layout()
    return fig


# ── Chart 4: Monthly Price Trends ────────────────────────────────────

def chart_monthly_trends(df):
    fig, ax = plt.subplots(figsize=(14, 6))

    monthly = df.groupby("departure_month_num").agg(
        mean_price=("price_cny", "mean"),
        std_price=("price_cny", "std"),
        count=("flight_id", "count"),
    ).reset_index()

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

    ax.fill_between(range(12),
                    monthly["mean_price"] - monthly["std_price"],
                    monthly["mean_price"] + monthly["std_price"],
                    alpha=0.2, color="steelblue", label="+/- 1 Std Dev")
    ax.plot(range(12), monthly["mean_price"], "o-", color="steelblue",
            linewidth=2.5, markersize=8, label="Mean Price")

    # Annotate peak/off-peak
    peak_idx = monthly["mean_price"].idxmax()
    off_idx = monthly["mean_price"].idxmin()
    ax.annotate(f"Peak: {months[peak_idx]}\n{monthly.loc[peak_idx, 'mean_price']:.0f} CNY",
                xy=(peak_idx, monthly.loc[peak_idx, "mean_price"]),
                fontsize=11, fontweight="bold", color=PEAK_COLOR,
                xytext=(peak_idx, monthly.loc[peak_idx, "mean_price"] + 500),
                ha="center", arrowprops=dict(arrowstyle="->", color=PEAK_COLOR))
    ax.annotate(f"Low: {months[off_idx]}\n{monthly.loc[off_idx, 'mean_price']:.0f} CNY",
                xy=(off_idx, monthly.loc[off_idx, "mean_price"]),
                fontsize=11, fontweight="bold", color="green",
                xytext=(off_idx, monthly.loc[off_idx, "mean_price"] - 500),
                ha="center", arrowprops=dict(arrowstyle="->", color="green"))

    ax.set_xticks(range(12))
    ax.set_xticklabels(months)
    ax.set_title("Monthly Price Trends — China to UK Flights (2025)")
    ax.set_xlabel("Month")
    ax.set_ylabel("Average Price (CNY)")
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig


# ── Chart 5: Departure Time vs Price ─────────────────────────────────

def chart_departure_time(df):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    # Time-of-day buckets
    order = ["Red-eye (00-06)", "Morning (06-12)", "Afternoon (12-18)", "Evening (18-24)"]
    df["tod_ordered"] = pd.Categorical(df["time_of_day"], categories=order, ordered=True)

    sns.barplot(data=df, x="tod_ordered", y="price_cny", ax=ax1,
                palette=["#2E86AB", "#6AB0B2", "#E9724C", "#A23B72"], ci=None)
    ax1.set_title("Price by Time of Day")
    ax1.set_xlabel("Time of Day")
    ax1.set_ylabel("Average Price (CNY)")

    # Hourly scatter
    hourly = df.groupby("departure_hour").agg(
        mean_price=("price_cny", "mean"),
        count=("flight_id", "count"),
    ).reset_index()

    ax2.scatter(hourly["departure_hour"], hourly["mean_price"],
                s=hourly["count"] / 10, c=hourly["mean_price"],
                cmap="viridis", alpha=0.7, edgecolors="black", linewidth=0.5)
    ax2.set_title("Hourly Departure Price (point size = volume)")
    ax2.set_xlabel("Departure Hour")
    ax2.set_ylabel("Average Price (CNY)")
    ax2.set_xticks(range(0, 24, 2))
    ax2.grid(True, alpha=0.3)

    fig.suptitle("Departure Time vs Price", fontsize=16, y=1.02)
    fig.tight_layout()
    return fig


# ── Chart 6: Day of Week ─────────────────────────────────────────────

def chart_day_of_week(df):
    fig, ax = plt.subplots(figsize=(12, 6))

    dow_order = ["Monday", "Tuesday", "Wednesday", "Thursday",
                 "Friday", "Saturday", "Sunday"]
    df["dow_ordered"] = pd.Categorical(df["departure_day_of_week"],
                                       categories=dow_order, ordered=True)

    colors = ["#6AB0B2" if d in ["Tuesday", "Wednesday"] else
              "#E9724C" if d in ["Friday", "Sunday"] else
              "#2E86AB" for d in dow_order]

    sns.barplot(data=df, x="dow_ordered", y="price_cny", palette=colors, ax=ax, ci=None)
    ax.set_title("Average Price by Day of Week")
    ax.set_xlabel("Day of Week")
    ax.set_ylabel("Average Price (CNY)")

    # Annotate cheapest/most expensive
    dow_means = df.groupby("departure_day_of_week")["price_cny"].mean()
    best = dow_means.idxmin()
    worst = dow_means.idxmax()
    ax.annotate(f"Cheapest: {best}\n{dow_means[best]:.0f} CNY",
                xy=(dow_order.index(best), dow_means[best]),
                fontsize=11, color="green", fontweight="bold",
                xytext=(dow_order.index(best), dow_means[best] - 500),
                ha="center", arrowprops=dict(arrowstyle="->", color="green"))
    ax.annotate(f"Most Expensive: {worst}\n{dow_means[worst]:.0f} CNY",
                xy=(dow_order.index(worst), dow_means[worst]),
                fontsize=11, color=PEAK_COLOR, fontweight="bold",
                xytext=(dow_order.index(worst), dow_means[worst] + 500),
                ha="center", arrowprops=dict(arrowstyle="->", color=PEAK_COLOR))

    fig.tight_layout()
    return fig


# ── Chart 7: Route Comparison ────────────────────────────────────────

def chart_route_comparison(df):
    fig, ax = plt.subplots(figsize=(12, 8))

    route_data = df.groupby("route").agg(
        mean_price=("price_cny", "mean"),
        direct_pct=("is_direct", lambda x: x.mean() * 100),
    ).reset_index().sort_values("mean_price")

    bars = ax.barh(range(len(route_data)), route_data["mean_price"],
                   color=[DIRECT_COLOR if dp > 50 else CONNECT_COLOR
                          for dp in route_data["direct_pct"]])
    ax.set_yticks(range(len(route_data)))
    ax.set_yticklabels(route_data["route"])
    ax.set_title("Average Price by Route (color = % direct flights)")
    ax.set_xlabel("Average Price (CNY)")
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=DIRECT_COLOR),
               plt.Rectangle((0, 0), 1, 1, fc=CONNECT_COLOR)],
              ["Mostly Direct", "Mostly Connecting"])
    ax.grid(True, axis="x", alpha=0.3)
    fig.tight_layout()
    return fig


# ── Chart 8: airline x month heatmap ─────────────────────────────────

def chart_heatmap(df):
    fig, ax = plt.subplots(figsize=(14, 8))

    pivot = df.pivot_table(values="price_cny", index="airline",
                           columns="departure_month_num", aggfunc="mean")

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun",
              "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    pivot.columns = months

    sns.heatmap(pivot, annot=True, fmt=".0f", cmap="YlOrRd",
                linewidths=0.5, ax=ax, cbar_kws={"label": "Avg Price (CNY)"})
    ax.set_title("Average Price Heatmap: Airline vs Month (CNY)", fontsize=14)
    ax.set_xlabel("Month")
    ax.set_ylabel("Airline")
    fig.tight_layout()
    return fig


# ── Main ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    os.makedirs("outputs/figures", exist_ok=True)

    print("Loading data...")
    df = load_data()
    print(f"Loaded {len(df):,} records")

    print("\nGenerating charts...")
    chart_airline_prices(df)
    save_fig(plt.gcf(), "01_airline_price_comparison.png")

    chart_booking_window(df)
    save_fig(plt.gcf(), "02_booking_window.png")

    chart_direct_vs_connecting(df)
    save_fig(plt.gcf(), "03_direct_vs_connecting.png")

    chart_monthly_trends(df)
    save_fig(plt.gcf(), "04_monthly_trends.png")

    chart_departure_time(df)
    save_fig(plt.gcf(), "05_departure_time.png")

    chart_day_of_week(df)
    save_fig(plt.gcf(), "06_day_of_week.png")

    chart_route_comparison(df)
    save_fig(plt.gcf(), "07_route_comparison.png")

    chart_heatmap(df)
    save_fig(plt.gcf(), "08_heatmap_airline_month.png")

    print("\nAll charts generated in outputs/figures/")
