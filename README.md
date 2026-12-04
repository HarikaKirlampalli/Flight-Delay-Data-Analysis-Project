# ✈️ Flight Delay and Passenger Traffic Analytics Dashboard
**Codegnan Hackathon – Team Code Vanguards**

A Streamlit app that ingests a flight delay dataset, computes on-time performance
KPIs, flags statistically unusual delay patterns (z-score / IQR, optional Isolation
Forest), lets an analyst drill down, and exports an Excel performance report.

## 1. Run it (5 minutes)
```bash
pip install -r requirements.txt
streamlit run app.py
```
Login: `admin / Admin@123` (can upload data) or `analyst / Analyst@123`.
New users can register from the Login screen (they get the Analyst role).
**Change the default passwords before real use.**

No dataset yet? Log in as admin → *1. Data ingestion* → **Load DEMO data**
(or upload `sample_flights.csv` + `sample_airlines.csv`, included in this folder).

## 2. Use the real dataset (Kaggle 2015 Flight Delays)
1. Download from https://www.kaggle.com/datasets/usdot/flight-delays
   (`flights.csv`, `airlines.csv`).
2. `flights.csv` is ~565 MB, so make a sample first:
   ```bash
   python tools/sample_kaggle.py path/to/flights.csv 300000
   ```
   This creates `flights_sample.csv`.
3. In the app (Admin) upload `flights_sample.csv` and `airlines.csv` → **Clean & process**.

Other CSVs also work if they have airline, origin, destination, a date (or
scheduled departure datetime) and either a delay column or scheduled + actual
departure datetimes.

## 3. Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit app: login + 4 modules |
| `cleaning.py` | Module 1 – ingestion & cleaning, feature engineering |
| `kpis.py` | Module 2 – on-time %, avg delay by route/airline/time-of-day, trends, heatmap, seasons |
| `anomaly.py` | Module 3 – z-score, IQR, Isolation Forest, method comparison |
| `report.py` | Module 4 – Excel report export |
| `db.py` | SQLite tables: Flights, Airlines, Routes, DelayRecords, AnomalyFlags |
| `auth.py` | Internal login (salted PBKDF2 hashes in SQLite) |
| `sample_data.py` | Demo data generator |
| `tools/sample_kaggle.py` | Makes a small sample of the huge Kaggle file |

## 4. Key definitions (explain these in your viva / demo)
- **On time** = arrival delay ≤ 15 minutes (US DOT standard; adjustable in the sidebar).
- **Average delay** counts early arrivals as 0 minutes.
- **Time slots:** Morning 05–11, Afternoon 12–16, Evening 17–20, Night 21–04.
- **Z-score flag:** route's average delay (or % late flights) is more than 2 standard
  deviations above the average route. Routes with fewer than 30 flights are ignored.
- **IQR flag:** value above Q3 + 1.5 × IQR (box-plot outlier rule).
- **Isolation Forest:** optional ML comparison; only flags routes worse than median.
- Cancelled flights are excluded from delay statistics.

## 5. Demo flow (matches the brief)
1. Admin uploads dataset → cleaning summary shown
2. KPI dashboard: trends by route / airline / time of day / season
3. Anomaly engine flags routes and route + time-slot combinations
4. Drill-down into a flagged route (or a flight number)
5. Export the Excel report

## 6. Deploy on Streamlit Cloud
Push this folder to GitHub → https://share.streamlit.io → New app → select `app.py`.
Note: Streamlit Cloud storage is temporary, so the Admin must re-upload (or click
*Load DEMO data*) after the app restarts.

## 7. Limitations / future scope
- Passenger load data (booked seats, capacity) is not in the Kaggle dataset, so it is not included.
- Add a passenger-load module (load factor vs delay) if you have such data.
- Possible extensions: delay prediction model, airport-level map, email alerts for flagged routes.
