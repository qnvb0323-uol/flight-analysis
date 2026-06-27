# China-UK Flight Price Analysis

A comprehensive data analysis project exploring flight pricing dynamics between China and the United Kingdom. This project analyzes price variations across airlines, booking windows, seasons, departure times, and routes to uncover actionable insights for travelers.

## Research Questions

1. **Airline Price Comparison** — How do prices vary across different carriers?
2. **Booking Window Optimization** — When is the best time to book for the lowest prices?
3. **Direct vs. Connecting Flights** — What is the cost-benefit trade-off?
4. **Seasonal Trends** — How do prices fluctuate throughout the year?
5. **Departure Time Impact** — Does time of day affect pricing?
6. **Day of Week Variation** — Which days offer the best deals?
7. **Route Comparison** — How do different city pairs compare?

## Dataset

The analysis uses a synthetic dataset of 10,000 China-UK flight records, carefully constructed to reflect real-world pricing patterns including:

- 16 airlines operating China-UK routes
- Direct and connecting flight options
- Full-year 2025 departure dates
- Multiple origin/destination cities
- Realistic pricing influenced by seasonality, booking window, day of week, departure time, and airline positioning

## Key Findings

| Insight | Finding |
|---------|---------|
| Cheapest Airline | Turkish Airlines (2,637 RMB avg) |
| Best Booking Window | 1-2 months before departure (3,361 RMB avg) |
| Direct vs Connecting | Connecting flights save 44% (2,471 RMB) |
| Peak Season | Summer — 31% above off-peak |
| Cheapest Day | Wednesday (3,404 RMB) |
| Best Time | Red-eye departures (00:00-06:00) |

## Project Structure

```
flight-analysis/
├── data/
│   ├── raw/                          # Raw generated data
│   └── processed/                    # Cleaned dataset + quality report
├── src/
│   ├── generate_data.py              # Data generation script
│   ├── clean_data.py                 # Data cleaning pipeline
│   ├── analyze.py                    # Statistical analysis
│   └── visualize.py                  # Chart generation
├── outputs/
│   └── figures/                      # 8 publication-quality charts
├── notebooks/                        # Jupyter notebooks (optional)
├── ANALYSIS_CONCLUSIONS.md          # Detailed findings
├── PROJECT_DESCRIPTION.md           # CV-ready project description
└── README.md                        # This file
```

## Visualizations

The project generates 8 charts including:

1. **Airline Price Comparison** — Bar chart + box plot of pricing by carrier
2. **Booking Window Analysis** — Optimal booking time visualization
3. **Direct vs Connecting** — Cost-benefit comparison
4. **Monthly Price Trends** — Seasonal patterns throughout 2025
5. **Departure Time Impact** — Hourly price variation
6. **Day of Week** — Cheapest days to fly
7. **Route Comparison** — Price by city pair
8. **Airline x Month Heatmap** — Combined price matrix

## Requirements

- Python 3.7+
- pandas, numpy, matplotlib, seaborn, scipy

## Usage

```bash
# Generate data
python src/generate_data.py

# Clean data
python src/clean_data.py

# Run analysis
python src/analyze.py

# Generate visualizations
python src/visualize.py
```
