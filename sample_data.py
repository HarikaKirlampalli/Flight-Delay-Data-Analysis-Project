"""
sample_data.py - creates a realistic DEMO dataset (Kaggle-2015 style columns)
so the app can be tested without downloading anything.
Built-in patterns: evening flights delay more, summer/monsoon months worse,
a few routes are deliberately delay-prone (the anomaly engine should find them).
"""
import numpy as np
import pandas as pd


def make_sample(n: int = 60000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    airports = ["ATL", "LAX", "ORD", "DFW", "DEN", "JFK", "SFO", "SEA", "LAS", "MCO",
                "EWR", "CLT", "PHX", "IAH", "MIA", "BOS", "MSP", "DTW", "PHL", "LGA"]
    airlines = ["AA", "DL", "UA", "WN", "B6", "AS", "NK", "F9"]
    airline_bias = dict(zip(airlines, [2, -2, 3, 0, 5, -3, 7, 4]))

    # Fixed route list (each airport pair appears in both directions)
    routes = [(a, b) for a in airports for b in airports if a != b]
    rng.shuffle(routes)
    routes = routes[:120]
    bad_routes = set(routes[:6])                    # deliberately delay-prone

    month = rng.integers(1, 13, n)
    day = rng.integers(1, 29, n)
    hour_w = np.array([4, 6, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6, 6, 5, 4, 3, 2, 1, 1], dtype=float)
    hour = rng.choice(np.arange(5, 24), n, p=hour_w / hour_w.sum())
    minute = rng.integers(0, 60, n)

    r_idx = rng.integers(0, len(routes), n)
    origin = np.array([routes[i][0] for i in r_idx])
    dest = np.array([routes[i][1] for i in r_idx])
    airline = rng.choice(airlines, n)
    flight_no = rng.integers(100, 2500, n)

    base = rng.gamma(2.0, 4.0, n) - 8                         # mostly small / early
    base += np.where(hour >= 17, 9, 0) + np.where(hour >= 20, 6, 0)   # evening effect
    base += np.where(np.isin(month, [6, 7, 8, 12]), 6, 0)             # summer / holiday
    base += np.where(np.isin(month, [7, 8, 9]), 3, 0)                 # monsoon-ish
    base += np.array([airline_bias[a] for a in airline])
    base += np.array([14 if (o, d) in bad_routes else 0 for o, d in zip(origin, dest)])
    spike = rng.random(n) < 0.08                                      # rare big delays
    base += np.where(spike, rng.exponential(60, n), 0)
    arr_delay = np.round(base).astype(int)

    cancelled = (rng.random(n) < 0.015).astype(int)

    df = pd.DataFrame({
        "YEAR": 2015, "MONTH": month, "DAY": day,
        "AIRLINE": airline, "FLIGHT_NUMBER": flight_no,
        "ORIGIN_AIRPORT": origin, "DESTINATION_AIRPORT": dest,
        "SCHEDULED_DEPARTURE": hour * 100 + minute,
        "DEPARTURE_DELAY": arr_delay + rng.integers(-3, 4, n),
        "ARRIVAL_DELAY": arr_delay,
        "CANCELLED": cancelled,
    })

    # delay reasons only when late by 15+ minutes (as in the real DOT data)
    late = arr_delay >= 15
    w = rng.dirichlet([2, 0.2, 3, 3, 1.5], n)
    for i, col in enumerate(["AIR_SYSTEM_DELAY", "SECURITY_DELAY", "AIRLINE_DELAY",
                             "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]):
        df[col] = np.where(late, np.round(arr_delay * w[:, i]), np.nan)

    df.loc[cancelled == 1, ["DEPARTURE_DELAY", "ARRIVAL_DELAY"]] = np.nan
    return df


def make_airlines() -> pd.DataFrame:
    return pd.DataFrame({
        "IATA_CODE": ["AA", "DL", "UA", "WN", "B6", "AS", "NK", "F9"],
        "AIRLINE": ["American Airlines", "Delta Air Lines", "United Airlines",
                    "Southwest Airlines", "JetBlue Airways", "Alaska Airlines",
                    "Spirit Air Lines", "Frontier Airlines"],
    })


if __name__ == "__main__":
    make_sample().to_csv("sample_flights.csv", index=False)
    make_airlines().to_csv("sample_airlines.csv", index=False)
    print("Created sample_flights.csv and sample_airlines.csv")
