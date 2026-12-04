"""
db.py  -  SQLite storage of the key entities
--------------------------------------------
Flights, Airlines, Routes, DelayRecords, AnomalyFlags
"""
import os
import sqlite3

import pandas as pd

from cleaning import REASON_COLS

DB_PATH = os.path.join("data", "app.db")


def save_entities(df: pd.DataFrame) -> None:
    """Split the clean table into the 4 data entities and store them."""
    os.makedirs("data", exist_ok=True)
    d = df.reset_index(drop=True).copy()
    d["flight_id"] = d.index + 1

    airlines = d[["airline", "airline_name"]].drop_duplicates().rename(
        columns={"airline": "airline_code"})
    routes = d[["route", "origin", "destination"]].drop_duplicates()
    flights = d[["flight_id", "date", "flight_number", "airline", "route", "hour",
                 "time_slot", "cancelled"]].copy()
    flights["date"] = flights["date"].dt.strftime("%Y-%m-%d")
    delay_records = d[["flight_id", "dep_delay", "delay_min", "delay_pos",
                       "is_on_time"] + REASON_COLS].copy()
    delay_records["is_on_time"] = delay_records["is_on_time"].astype(int)
    flights["cancelled"] = flights["cancelled"].astype(int)

    with sqlite3.connect(DB_PATH) as c:
        airlines.to_sql("Airlines", c, if_exists="replace", index=False)
        routes.to_sql("Routes", c, if_exists="replace", index=False)
        flights.to_sql("Flights", c, if_exists="replace", index=False, chunksize=50_000)
        delay_records.to_sql("DelayRecords", c, if_exists="replace", index=False, chunksize=50_000)


def save_anomaly_flags(flags: pd.DataFrame) -> None:
    """Store the flagged routes / slots (AnomalyFlags table)."""
    f = flags[flags["flag"]].copy()
    with sqlite3.connect(DB_PATH) as c:
        f.to_sql("AnomalyFlags", c, if_exists="replace", index=False)


def run_query(sql: str) -> pd.DataFrame:
    with sqlite3.connect(DB_PATH) as c:
        return pd.read_sql_query(sql, c)
