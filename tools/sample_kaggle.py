"""
tools/sample_kaggle.py
----------------------
The Kaggle flights.csv has 5.8 MILLION rows (~565 MB) - too big to upload
into the dashboard. Run this once to make a small random sample:

    python tools/sample_kaggle.py path/to/flights.csv 300000

Output: flights_sample.csv  (upload this one in the app)
"""
import sys
import pandas as pd

src = sys.argv[1] if len(sys.argv) > 1 else "flights.csv"
n = int(sys.argv[2]) if len(sys.argv) > 2 else 300000

use = ["YEAR", "MONTH", "DAY", "AIRLINE", "FLIGHT_NUMBER", "ORIGIN_AIRPORT",
       "DESTINATION_AIRPORT", "SCHEDULED_DEPARTURE", "DEPARTURE_DELAY",
       "ARRIVAL_DELAY", "CANCELLED", "AIR_SYSTEM_DELAY", "SECURITY_DELAY",
       "AIRLINE_DELAY", "LATE_AIRCRAFT_DELAY", "WEATHER_DELAY"]

df = pd.read_csv(src, usecols=use, low_memory=False)
print("Rows in original file:", len(df))
df = df.sample(min(n, len(df)), random_state=42)
df.to_csv("flights_sample.csv", index=False)
print("Saved flights_sample.csv with", len(df), "rows")
