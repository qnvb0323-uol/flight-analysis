#!/usr/bin/env python3
"""
generate_data.py
Generate a realistic synthetic dataset of China-UK flight prices.

Since real-time flight price data requires paid APIs, this script creates a
statistically grounded synthetic dataset based on known pricing patterns:
  - Seasonality (summer peak, Chinese New Year, off-peak winter)
  - Booking window (sweet spot at 6-8 weeks)
  - Day-of-week effects (Tue/Wed cheapest)
  - Airline positioning (full-service vs connecting carriers)
  - Direct vs 1-stop tradeoffs
  - Departure time pricing
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

random.seed(42)
np.random.seed(42)

# ── 1. Route definitions ─────────────────────────────────────────────

AIRLINES = {
    "Air China":            ("CA", 5000, True),
    "China Southern":       ("CZ", 4800, True),
    "China Eastern":        ("MU", 4900, True),
    "British Airways":      ("BA", 6500, True),
    "Virgin Atlantic":      ("VS", 6200, True),
    "Cathay Pacific":       ("CX", 4500, False),
    "Emirates":             ("EK", 3800, False),
    "Etihad Airways":       ("EY", 3700, False),
    "Qatar Airways":        ("QR", 3900, False),
    "Singapore Airlines":   ("SQ", 4200, False),
    "Finnair":              ("AY", 4100, False),
    "KLM":                  ("KL", 4300, False),
    "Air France":           ("AF", 4400, False),
    "Turkish Airlines":     ("TK", 3500, False),
    "Lufthansa":            ("LH", 4500, False),
    "Swiss International":  ("LX", 4600, False),
}

STOPOVER_CITIES = {
    "CX": "Hong Kong",
    "EK": "Dubai",
    "EY": "Abu Dhabi",
    "QR": "Doha",
    "SQ": "Singapore",
    "AY": "Helsinki",
    "KL": "Amsterdam",
    "AF": "Paris",
    "TK": "Istanbul",
    "LH": "Frankfurt",
    "LX": "Zurich",
}

CHINA_TO_UK_DIRECT = [
    ("Beijing", "Beijing Capital International", "PEK", "London", "London Heathrow", "LHR"),
    ("Beijing", "Beijing Daxing International", "PKX", "London", "London Heathrow", "LHR"),
    ("Shanghai", "Shanghai Pudong International", "PVG", "London", "London Heathrow", "LHR"),
    ("Shanghai", "Shanghai Pudong International", "PVG", "London", "London Gatwick", "LGW"),
    ("Guangzhou", "Guangzhou Baiyun International", "CAN", "London", "London Heathrow", "LHR"),
    ("Shenzhen", "Shenzhen Bao'an International", "SZX", "London", "London Heathrow", "LHR"),
]

UK_TO_CHINA_DIRECT = [
    ("London", "London Heathrow", "LHR", "Beijing", "Beijing Capital International", "PEK"),
    ("London", "London Heathrow", "LHR", "Shanghai", "Shanghai Pudong International", "PVG"),
    ("London", "London Gatwick", "LGW", "Shanghai", "Shanghai Pudong International", "PVG"),
    ("London", "London Heathrow", "LHR", "Guangzhou", "Guangzhou Baiyun International", "CAN"),
    ("Manchester", "Manchester Airport", "MAN", "Beijing", "Beijing Capital International", "PEK"),
]

CITY_PAIRS_CONNECTING = [
    ("Beijing", "PEK", "London", "LHR"),
    ("Beijing", "PEK", "London", "LGW"),
    ("Shanghai", "PVG", "London", "LHR"),
    ("Shanghai", "PVG", "London", "LGW"),
    ("Guangzhou", "CAN", "London", "LHR"),
    ("Shenzhen", "SZX", "London", "LHR"),
    ("London", "LHR", "Beijing", "PEK"),
    ("London", "LHR", "Shanghai", "PVG"),
    ("London", "LGW", "Shanghai", "PVG"),
    ("London", "LHR", "Guangzhou", "CAN"),
    ("Manchester", "MAN", "Beijing", "PEK"),
    ("London", "LHR", "Shenzhen", "SZX"),
]

# ── 2. Pricing multipliers ───────────────────────────────────────────

SEASONALITY = {
    1: 0.75, 2: 0.80, 3: 0.85, 4: 0.90, 5: 0.95,
    6: 1.15, 7: 1.35, 8: 1.40, 9: 1.10,
    10: 0.95, 11: 0.75, 12: 1.05,
}

CNY_WINDOW = {"start": (1, 20), "end": (2, 15), "multiplier": 1.35}


def booking_window_mult(days_before):
    if days_before <= 3:
        return 1.50
    elif days_before <= 7:
        return 1.30
    elif days_before <= 14:
        return 1.15
    elif days_before <= 30:
        return 1.00
    elif days_before <= 60:
        return 0.85
    elif days_before <= 90:
        return 0.90
    elif days_before <= 180:
        return 0.95
    else:
        return 1.10


DOW_MULTIPLIER = {
    0: 1.00, 1: 0.90, 2: 0.88, 3: 1.05,
    4: 1.15, 5: 1.10, 6: 1.15,
}


def departure_hour_mult(hour):
    if 0 <= hour <= 5:
        return 0.80
    elif 6 <= hour <= 8:
        return 0.90
    elif 9 <= hour <= 11:
        return 1.05
    elif 12 <= hour <= 14:
        return 1.15
    elif 15 <= hour <= 17:
        return 1.10
    elif 18 <= hour <= 21:
        return 1.05
    else:
        return 0.95


# ── 3. Record generation ─────────────────────────────────────────────

def is_cny_period(date):
    m, d = date.month, date.day
    sm, sd = CNY_WINDOW["start"]
    em, ed = CNY_WINDOW["end"]
    if m == sm and d >= sd:
        return True
    if m == em and d <= ed:
        return True
    if sm < m < em:
        return True
    return False


def gen_flight_hour():
    weights = [8]*6 + [15]*3 + [20]*3 + [25]*3 + [20]*3 + [12]*4 + [5]*2
    return random.choices(range(24), weights=weights, k=1)[0]


def gen_conn_time():
    return round(random.uniform(3.0, 10.0) + np.random.exponential(2.0), 1)


def generate_dataset(n_records=10000):
    rows = []

    for i in range(n_records):
        direction = random.choices(["CHN->UK", "UK->CHN"], weights=[52, 48])[0]
        is_direct = random.random() < 0.35

        if is_direct:
            pool = CHINA_TO_UK_DIRECT if direction == "CHN->UK" else UK_TO_CHINA_DIRECT
            oc, oa, o_code, dc, da, d_code = random.choice(pool)
        else:
            oc, o_code, dc, d_code = random.choice(CITY_PAIRS_CONNECTING)
            oa = f"{oc} International"
            da = f"{dc} Airport"

        if is_direct:
            candidates = [n for n, (_, _, dc) in AIRLINES.items() if dc]
        else:
            candidates = [n for n, (_, _, dc) in AIRLINES.items() if not dc]
        airline_name = random.choice(candidates)
        airline_code = AIRLINES[airline_name][0]

        start = datetime(2025, 1, 1)
        dep_date = start + timedelta(days=random.randint(0, 364))
        days_before = random.randint(1, 365)
        book_date = dep_date - timedelta(days=days_before)
        dep_hour = gen_flight_hour()
        direct_dur = random.uniform(10.5, 12.5)

        if is_direct:
            duration = round(direct_dur, 1)
            stopover = None
        else:
            stopover = STOPOVER_CITIES.get(airline_code, "Unknown")
            duration = round(direct_dur + gen_conn_time(), 1)

        # Price calculation
        base = AIRLINES[airline_name][1]
        sm = CNY_WINDOW["multiplier"] if is_cny_period(dep_date) else SEASONALITY[dep_date.month]
        bm = booking_window_mult(days_before)
        dm = DOW_MULTIPLIER[dep_date.weekday()]
        hm = departure_hour_mult(dep_hour)
        rm = 1.0 if is_direct else 0.68
        dx = 1.0 if direction == "CHN->UK" else 0.95
        noise = np.random.normal(1.0, 0.04)

        price = round(base * sm * bm * dm * hm * rm * dx * noise, 2)
        price = max(price, 1500)

        seasons = {12: "Winter", 1: "Winter", 2: "Winter",
                   3: "Spring", 4: "Spring", 5: "Spring",
                   6: "Summer", 7: "Summer", 8: "Summer"}

        rows.append({
            "flight_id": f"FL{direction[:2]}{airline_code}{i+1:05d}",
            "airline": airline_name,
            "airline_code": airline_code,
            "origin_city": oc,
            "origin_airport": oa,
            "origin_code": o_code,
            "dest_city": dc,
            "dest_airport": da,
            "dest_code": d_code,
            "direction": direction,
            "is_direct": is_direct,
            "stopover_city": stopover,
            "departure_date": dep_date.strftime("%Y-%m-%d"),
            "departure_day_of_week": dep_date.strftime("%A"),
            "departure_month": dep_date.strftime("%B"),
            "departure_month_num": dep_date.month,
            "departure_season": seasons.get(dep_date.month, "Autumn"),
            "booking_date": book_date.strftime("%Y-%m-%d"),
            "days_before_departure": days_before,
            "departure_hour": dep_hour,
            "flight_duration_hours": duration,
            "price_cny": price,
            "price_gbp": round(price * 0.11, 2),
        })

    return pd.DataFrame(rows)


if __name__ == "__main__":
    print("Generating China-UK flight data...")
    df = generate_dataset(10000)
    df.to_csv("data/raw/china_uk_flights_raw.csv", index=False)
    print(f"Saved {len(df)} rows")
    print(f"Price range: {df['price_cny'].min():.0f} - {df['price_cny'].max():.0f} CNY")
    print(f"Direct: {df['is_direct'].mean()*100:.1f}% | Connecting: {(~df['is_direct']).mean()*100:.1f}%")
    print(f"Airlines: {df['airline'].nunique()} | City pairs: {df.groupby(['origin_city','dest_city']).ngroups}")
