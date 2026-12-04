"""
cleaning.py  -  Module 1: Data ingestion & cleaning
---------------------------------------------------
Reads a flight schedule / delay CSV (Kaggle "2015 Flight Delays" format OR a
generic format with columns like flight_number, airline, origin, destination,
scheduled_departure, actual_departure ...) and converts it to ONE clean,
standard table used by every other module.
"""
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# 1. Column aliases  (standard name -> possible names in the uploaded file)
# ---------------------------------------------------------------------------
ALIASES = {
    "date": ["date", "flight_date", "fl_date"],
    "year": ["year"],
    "month": ["month"],
    "day": ["day", "day_of_month"],
    "flight_number": ["flight_number", "flight_no", "flight", "flightnum", "flight_num"],
    "airline": ["airline", "carrier", "airline_code", "op_unique_carrier",
                "unique_carrier", "reporting_airline"],
    "origin": ["origin", "origin_airport", "origin_code", "source", "from"],
    "destination": ["destination", "destination_airport", "dest", "dest_airport", "to"],
    "sched_dep": ["scheduled_departure", "sched_dep", "scheduled_departure_time", "crs_dep_time"],
    "actual_dep": ["departure_time", "actual_departure", "actual_dep", "dep_time"],
    "sched_arr": ["scheduled_arrival", "sched_arr", "crs_arr_time"],
    "actual_arr": ["arrival_time", "actual_arrival", "actual_arr", "arr_time"],
    "dep_delay": ["departure_delay", "dep_delay", "dep_delay_minutes"],
    "arr_delay": ["arrival_delay", "arr_delay", "arr_delay_minutes"],
    "cancelled": ["cancelled", "canceled"],
    "delay_reason": ["delay_reason", "reason"],
    "air_system_delay": ["air_system_delay"],
    "security_delay": ["security_delay"],
    "airline_delay": ["airline_delay"],
    "late_aircraft_delay": ["late_aircraft_delay"],
    "weather_delay": ["weather_delay"],
}

REASON_COLS = ["air_system_delay", "security_delay", "airline_delay",
               "late_aircraft_delay", "weather_delay"]

REASON_LABELS = {
    "air_system_delay": "Air system (ATC / airport)",
    "security_delay": "Security",
    "airline_delay": "Airline",
    "late_aircraft_delay": "Late aircraft",
    "weather_delay": "Weather",
}

ON_TIME_MINUTES = 15  # DOT standard: arrival within 15 min of schedule = on time


# ---------------------------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------------------------
def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Lower-case column names and rename known aliases to standard names."""
    df = df.copy()
    df.columns = [str(c).strip().lower().replace(" ", "_") for c in df.columns]
    rename, used = {}, set()
    for std, names in ALIASES.items():
        for n in names:
            if n in df.columns and std not in used:
                rename[n] = std
                used.add(std)
                break
    return df.rename(columns=rename)


def _is_hhmm(series: pd.Series) -> bool:
    """True if the column holds times written like 5, 830, 1745 (HHMM numbers)."""
    return pd.api.types.is_numeric_dtype(series)


def _hhmm_to_minutes(series: pd.Series) -> pd.Series:
    """HHMM number -> minutes since midnight (2400 -> 0)."""
    s = pd.to_numeric(series, errors="coerce")
    return ((s // 100) % 24) * 60 + (s % 100)


def time_slot_from_hour(hour: pd.Series) -> pd.Series:
    """Morning 05-11, Afternoon 12-16, Evening 17-20, Night 21-04."""
    h = pd.to_numeric(hour, errors="coerce")
    slot = np.select(
        [h.between(5, 11), h.between(12, 16), h.between(17, 20), h.notna()],
        ["Morning", "Afternoon", "Evening", "Night"],
        default="Unknown",
    )
    return pd.Series(slot, index=hour.index)


def season_from_month(month: pd.Series) -> pd.Series:
    mapping = {12: "Winter", 1: "Winter", 2: "Winter",
               3: "Spring", 4: "Spring", 5: "Spring",
               6: "Summer", 7: "Summer", 8: "Summer",
               9: "Autumn", 10: "Autumn", 11: "Autumn"}
    return month.map(mapping)


def load_csv(file, sample_n: int | None = None, random_state: int = 42) -> pd.DataFrame:
    """Read a CSV (path or uploaded file). Optionally keep a random sample."""
    df = pd.read_csv(file, low_memory=False)
    if sample_n and len(df) > sample_n:
        df = df.sample(sample_n, random_state=random_state).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 3. Main cleaning function
# ---------------------------------------------------------------------------
def clean_flights(raw: pd.DataFrame, airlines: pd.DataFrame | None = None):
    """
    Returns (clean_df, report_dict).

    clean_df columns:
      date, month_start, year, month, dow, hour, time_slot, season, is_monsoon,
      flight_number, airline, airline_name, origin, destination, route,
      delay_min (raw, early = negative), delay_pos (early = 0), is_on_time,
      is_delayed, cancelled + delay reason columns
    """
    report = {"rows_uploaded": int(len(raw))}
    df = standardize_columns(raw)

    # ---- required columns --------------------------------------------------
    missing = [c for c in ["airline", "origin", "destination"] if c not in df.columns]
    if missing:
        raise ValueError(
            f"Missing required column(s): {missing}. "
            "Your file needs airline, origin and destination columns."
        )

    # ---- duplicates --------------------------------------------------------
    before = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    report["duplicates_removed"] = int(before - len(df))

    # ---- scheduled departure: hour + datetime ------------------------------
    sched_dt = None
    if "sched_dep" in df.columns:
        if _is_hhmm(df["sched_dep"]):
            mins = _hhmm_to_minutes(df["sched_dep"])
            df["hour"] = (mins // 60).astype("Int64")
        else:
            sched_dt = pd.to_datetime(df["sched_dep"], errors="coerce")
            df["hour"] = sched_dt.dt.hour.astype("Int64")
    else:
        df["hour"] = pd.array([pd.NA] * len(df), dtype="Int64")

    # ---- date --------------------------------------------------------------
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"], errors="coerce")
    elif {"year", "month", "day"}.issubset(df.columns):
        df["date"] = pd.to_datetime(
            df[["year", "month", "day"]].apply(pd.to_numeric, errors="coerce"),
            errors="coerce",
        )
    elif sched_dt is not None:
        df["date"] = sched_dt.dt.normalize()
    else:
        raise ValueError(
            "Could not find a date. Provide a 'date' column, or YEAR/MONTH/DAY "
            "columns, or a scheduled_departure datetime column."
        )

    # ---- delay in minutes --------------------------------------------------
    def _numeric(col):
        return pd.to_numeric(df[col], errors="coerce") if col in df.columns else None

    arr_delay, dep_delay = _numeric("arr_delay"), _numeric("dep_delay")

    # If no delay column, compute it from scheduled vs actual datetimes.
    if arr_delay is None and dep_delay is None:
        if sched_dt is not None and "actual_dep" in df.columns and not _is_hhmm(df["actual_dep"]):
            actual = pd.to_datetime(df["actual_dep"], errors="coerce")
            dep_delay = (actual - sched_dt).dt.total_seconds() / 60
            dep_delay = dep_delay.where(dep_delay > -720, dep_delay + 1440)  # midnight wrap
        else:
            raise ValueError(
                "No delay information found. Provide an arrival_delay / departure_delay "
                "column, or scheduled_departure + actual_departure datetimes."
            )

    df["dep_delay"] = dep_delay if dep_delay is not None else np.nan
    if arr_delay is not None and dep_delay is not None:
        df["delay_min"] = arr_delay.fillna(dep_delay)
    else:
        df["delay_min"] = arr_delay if arr_delay is not None else dep_delay

    # ---- cancelled flights -------------------------------------------------
    if "cancelled" in df.columns:
        df["cancelled"] = pd.to_numeric(df["cancelled"], errors="coerce").fillna(0).astype(int) == 1
    else:
        df["cancelled"] = False
    report["cancelled_flights"] = int(df["cancelled"].sum())

    # Cancelled flights have no real delay -> keep them out of delay statistics
    df = df[~df["cancelled"]]

    # Remove rows we cannot analyse (no delay value, no date, no hour)
    before = len(df)
    df = df.dropna(subset=["delay_min", "date"])
    report["rows_missing_delay_or_date_removed"] = int(before - len(df))

    # ---- text columns ------------------------------------------------------
    for c in ["airline", "origin", "destination"]:
        df[c] = df[c].astype(str).str.strip().str.upper()
    if "flight_number" in df.columns:
        df["flight_number"] = df["flight_number"].astype(str).str.strip()
    else:
        df["flight_number"] = "UNKNOWN"

    # ---- airline full names (optional airlines.csv: IATA_CODE, AIRLINE) ----
    df["airline_name"] = df["airline"]
    if airlines is not None:
        a = standardize_columns(airlines)
        a.columns = [c.lower() for c in a.columns]
        code_col = next((c for c in ["iata_code", "airline_code", "code"] if c in a.columns), None)
        name_col = next((c for c in ["airline", "airline_name", "name"] if c in a.columns), None)
        if code_col and name_col:
            m = dict(zip(a[code_col].astype(str).str.upper(), a[name_col].astype(str)))
            df["airline_name"] = df["airline"].map(m).fillna(df["airline"])

    # ---- delay reason columns ---------------------------------------------
    for c in REASON_COLS:
        df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0) if c in df.columns else 0.0

    # ---- engineered features ----------------------------------------------
    df["route"] = df["origin"] + "-" + df["destination"]
    df["delay_pos"] = df["delay_min"].clip(lower=0)               # early arrival = 0 delay
    df["is_on_time"] = df["delay_min"] <= ON_TIME_MINUTES
    df["is_delayed"] = ~df["is_on_time"]
    df["year"] = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["dow"] = df["date"].dt.dayofweek                            # 0 = Monday
    df["month_start"] = df["date"].dt.to_period("M").dt.to_timestamp()
    df["time_slot"] = time_slot_from_hour(df["hour"].astype("float"))
    df["season"] = season_from_month(df["month"])
    df["is_monsoon"] = df["month"].between(6, 9)                   # Jun-Sep (Indian monsoon)

    keep = [
        "date", "month_start", "year", "month", "dow", "hour", "time_slot", "season",
        "is_monsoon", "flight_number", "airline", "airline_name", "origin",
        "destination", "route", "dep_delay", "delay_min", "delay_pos",
        "is_on_time", "is_delayed", "cancelled",
    ] + REASON_COLS
    out = df[keep].reset_index(drop=True)

    report["rows_final"] = int(len(out))
    report["date_from"] = str(out["date"].min().date()) if len(out) else "-"
    report["date_to"] = str(out["date"].max().date()) if len(out) else "-"
    report["airlines"] = int(out["airline"].nunique())
    report["routes"] = int(out["route"].nunique())
    return out, report
