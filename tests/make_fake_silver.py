"""Builds a tiny fake silver layer (same columns as the teammate's handoff) for a local smoke test.

Run:  python tests/make_fake_silver.py /tmp/fake/silver
"""
import os
import sys
import time
from datetime import datetime, timedelta

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

os.environ["TZ"] = "UTC"  # build test times as UTC
time.tzset()

out = sys.argv[1]
spark = SparkSession.builder.master("local[2]").config("spark.sql.session.timeZone", "UTC").getOrCreate()

def t(s):
    return datetime.strptime(s, "%Y-%m-%d %H:%M")

rows = []
def add(fips, ts, co, denom, ok=True, stale=False):
    rows.append((fips, "County", "NJ" if fips.startswith("34") else "NY", fips[:2], ts, co, denom, ok,
                 min(co / denom, 1.0), stale, False, ts.year))

A = "34003"  # reliable county, 1,000 customers
# Event 1 (paired with storm 1): 10:45-11:45 active, peak 8% at 11:00, restored (<=8) at 12:15
for hhmm, co in [("10:30", 5), ("10:45", 50), ("11:00", 80), ("11:15", 60), ("11:30", 30), ("11:45", 20), ("12:00", 9), ("12:15", 5), ("12:30", 4)]:
    add(A, t("2014-11-26 " + hhmm), co, 1000)
# Event 2 (no storm): ends because the data stops -> restored_by_gap
for hhmm, co in [("20:00", 30), ("20:15", 40)]:
    add(A, t("2014-12-10 " + hhmm), co, 1000)
add(A, t("2014-12-11 09:00"), 3, 1000)
# Events 3 and 4: two bursts 2 h apart -> two separate events (gap > 60 min)
add(A, t("2014-12-20 01:00"), 20, 1000)
add(A, t("2014-12-20 03:00"), 25, 1000)
# A stale reading that must be ignored
add(A, t("2014-12-28 05:00"), 900, 1000, stale=True)

B = "34013"  # unreliable county: no events at all
for hhmm in ["10:45", "11:00"]:
    add(B, t("2014-11-26 " + hhmm), 500, 1000, ok=False)

C = "36061"  # NY county whose data starts in December
add(C, t("2014-12-05 00:00"), 1, 1000)

out_cols = ["fips_code", "county", "state", "state_fips", "run_start_time", "customers_out", "denominator",
            "denominator_ok", "pct_out_capped", "stale_map", "low_coverage", "year"]
outages = spark.createDataFrame(rows, out_cols)
outages.write.mode("overwrite").partitionBy("year").parquet(f"{out}/outages")

storms = [
    # EVENT_ID, EPISODE_ID, EVENT_TYPE, county_fips, cz_type, begin, end, wind, hail, tor_ef, damage
    (1, 100, "Thunderstorm Wind", A, "C", t("2014-11-26 10:00"), t("2014-11-26 12:00"), 55.0, None, None, 1000.0),
    (2, 100, "Hail", A, "C", t("2014-11-26 10:10"), t("2014-11-26 10:20"), None, 1.0, None, 0.0),  # same episode
    (3, 200, "High Wind", A, "Z", t("2014-10-01 10:00"), t("2014-10-01 12:00"), 50.0, None, None, 0.0),  # before NJ data
    (4, 300, "Winter Storm", A, "Z", t("2014-12-15 00:00"), t("2014-12-15 06:00"), None, None, None, 0.0),  # no outage
    (5, 400, "Heavy Snow", A, "Z", t("2014-12-19 00:00"), t("2014-12-25 00:00"), None, None, None, 0.0),  # long episode
    (6, 500, "Tornado", C, "C", t("2014-11-20 00:00"), t("2014-11-20 01:00"), None, None, "EF1", 0.0),  # before NY data
    (7, 600, "Tornado", C, "C", t("2014-12-06 00:00"), t("2014-12-06 01:00"), None, None, "EF2", 0.0),  # NY, no outage
]
srows = []
for (eid, ep, typ, cf, cz, b, e, wind, hail, ef, dmg) in storms:
    srows.append((eid, ep, typ, cf, cf[:2], cz, b, e, (e - b).total_seconds() / 3600, -5.0,
                  (b - timedelta(hours=5)).hour, (b - timedelta(hours=5)).month, wind, hail, ef, None, None, dmg, b.year))
scols = ["EVENT_ID", "EPISODE_ID", "EVENT_TYPE", "county_fips", "STATE_FIPS", "cz_type", "begin_utc", "end_utc",
         "duration_hours", "tz_offset_h", "begin_local_hour", "begin_local_month", "wind_kts", "hail_in", "tor_ef",
         "TOR_LENGTH", "TOR_WIDTH", "damage_property_usd", "year"]
schema = ("EVENT_ID long, EPISODE_ID long, EVENT_TYPE string, county_fips string, STATE_FIPS string, cz_type string, "
          "begin_utc timestamp, end_utc timestamp, duration_hours double, tz_offset_h double, begin_local_hour int, "
          "begin_local_month int, wind_kts double, hail_in double, tor_ef string, TOR_LENGTH double, TOR_WIDTH double, "
          "damage_property_usd double, year int")
spark.createDataFrame(srows, schema).write.mode("overwrite").partitionBy("year").parquet(f"{out}/storms")

quality = spark.createDataFrame(
    [(A, 1000.0, True), (B, 1000.0, False), (C, 1000.0, True)], ["fips_code", "denominator", "denominator_ok"])
quality.write.mode("overwrite").parquet(f"{out}/county_quality")
print("fake silver written to", out)
spark.stop()
