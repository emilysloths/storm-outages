"""Phase 3a: turn silver outage readings into outage events (gold layer).

Reads  : <silver>/outages            (county x 15-minute reading, all years)
Writes : <out>/outage_events         (one row per outage event, partitioned by year)
         <out>/results/phase3_counts/events_<run>.csv   (row counts for the deck)
         <out>/results/benchmarks/phase3/<run>/          (step timings)

Event rules (defaults, all overridable with flags):
  * A reading is "active" when pct_out_capped >= --active-threshold (1%).
    Only counties with denominator_ok = true are used, because percent out
    is meaningless without a reliable customer count.
  * Readings flagged stale_map = true are dropped (stale outage maps).
  * Readings with customers_out missing are dropped and treated as a data
    gap. Silver sets pct_out_capped = 1.0 on those rows (100 % out) even
    though pct_out is null; about 6.8 M such rows sit in 2017-2021. The
    percent is recomputed here as customers_out / denominator, capped at 1.
  * Within a county, a gap of more than --gap-minutes (60) between two
    active readings starts a new event.
  * Restoration time = first moment after the peak when customers out fall
    to --restore-frac (10%) of the peak, or the end of the last reading
    before a data gap longer than --gap-minutes (EAGLE-I writes no row when
    0 customers are out). Which of the two decided it is kept in
    restored_by_gap.

All years are read together, so an outage that crosses midnight on
31 December is not split.

Example (on the cluster):
  build_outage_events.py --silver gs://storm-outages/silver \
      --out gs://storm-outages/gold_sakshi --years 2014
"""

import argparse
import time
from datetime import datetime, timezone

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--silver", required=True, help="Path to the silver folder, e.g. gs://storm-outages/silver")
    p.add_argument("--out", required=True, help="Your gold folder, e.g. gs://storm-outages/gold_sakshi")
    p.add_argument("--years", default="2014-2022", help="'2014', '2014-2016' or '2014,2015'")
    p.add_argument("--active-threshold", type=float, default=0.01)
    p.add_argument("--gap-minutes", type=float, default=60.0)
    p.add_argument("--restore-frac", type=float, default=0.10)
    p.add_argument("--reading-minutes", type=float, default=15.0)
    p.add_argument("--max-trail-days", type=float, default=30.0)
    p.add_argument("--run-label", default=None, help="Name for this run in the timing log")
    return p.parse_args()


def parse_years(text):
    years = set()
    for part in text.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            years.update(range(int(a), int(b) + 1))
        elif part:
            years.add(int(part))
    return sorted(years)


class Timer:
    """Collects step timings so the scaling slides use measured numbers."""

    def __init__(self):
        self.rows = []

    def step(self, name, fn):
        t0 = time.time()
        result = fn()
        secs = round(time.time() - t0, 1)
        self.rows.append((name, secs))
        print(f"[timing] {name}: {secs} s", flush=True)
        return result


def write_small_csv(spark, rows, header, path):
    """Write a small table as one CSV file (via Spark, so gs:// paths work)."""
    df = spark.createDataFrame(rows, header)
    df.coalesce(1).write.mode("overwrite").option("header", True).csv(path)


def main():
    args = parse_args()
    years = parse_years(args.years)
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    spark = (
        SparkSession.builder.appName("phase3_build_outage_events")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    timer = Timer()
    gap_s = args.gap_minutes * 60.0
    reading_s = args.reading_minutes * 60.0

    # ---- 1. Load readings -------------------------------------------------
    readings = (
        spark.read.parquet(f"{args.silver}/outages")
        .where(F.col("year").isin(years))
        .select(
            "fips_code", "state", "state_fips", "run_start_time", "customers_out",
            "denominator", "denominator_ok", "pct_out_capped", "stale_map",
            "low_coverage",
        )
    )
    n_readings = timer.step("count_readings", readings.count)
    n_missing = timer.step(
        "count_missing_customers_out", lambda: readings.where(F.col("customers_out").isNull()).count()
    )

    usable = readings.where(
        F.col("denominator_ok")
        & ~F.coalesce(F.col("stale_map"), F.lit(False))
        & F.col("customers_out").isNotNull()
        & (F.col("denominator") > 0)
    )
    # Recompute instead of trusting silver's pct_out_capped (1.0 where customers_out is null).
    pct = F.col("customers_out") / F.col("denominator")
    usable = usable.withColumn("pct_out_capped", F.when(pct > 1.0, F.lit(1.0)).otherwise(pct))
    usable = usable.withColumn("ts", F.col("run_start_time").cast("long"))
    usable = usable.withColumn("active", F.col("pct_out_capped") >= F.lit(args.active_threshold))

    # ---- 2. Number the events --------------------------------------------
    # Every reading (active or not) gets the id of the most recent event that
    # started at or before it, so readings after an event's active part
    # (customers trickling back) stay attached to that event; they are used
    # only to find the restoration time.
    w = Window.partitionBy("fips_code").orderBy("ts")
    w_run = w.rowsBetween(Window.unboundedPreceding, Window.currentRow)

    usable = usable.withColumn(
        "last_active_ts",
        F.last(F.when(F.col("active"), F.col("ts")), ignorenulls=True).over(w.rowsBetween(Window.unboundedPreceding, -1)),
    )
    usable = usable.withColumn(
        "starts_event",
        F.col("active") & (F.col("last_active_ts").isNull() | ((F.col("ts") - F.col("last_active_ts")) > gap_s)),
    )
    usable = usable.withColumn("event_seq", F.sum(F.col("starts_event").cast("int")).over(w_run))
    usable = usable.withColumn(
        "event_start_ts", F.last(F.when(F.col("starts_event"), F.col("ts")), ignorenulls=True).over(w_run)
    )
    # Gap to the county's next reading (any value); a long gap after the peak
    # means the data stopped, which EAGLE-I also uses for "0 customers out".
    usable = usable.withColumn("next_gap_s", F.lead("ts").over(w) - F.col("ts"))
    # Drop readings before a county's first event, and trailing low readings
    # more than --max-trail-days after the event started (they cannot matter
    # for restoration and would make the per-event lists very long).
    usable = usable.where(
        (F.col("event_seq") > 0)
        & (F.col("active") | ((F.col("ts") - F.col("event_start_ts")) <= F.lit(args.max_trail_days * 86400)))
    )

    # ---- 3. Summarise each event -----------------------------------------
    act = F.col("active")
    events = usable.groupBy("fips_code", "event_seq").agg(
        F.first("state", ignorenulls=True).alias("state"),
        F.first("state_fips", ignorenulls=True).alias("state_fips"),
        F.first("denominator", ignorenulls=True).alias("denominator"),
        F.min(F.when(act, F.col("ts"))).alias("start_ts"),
        F.max(F.when(act, F.col("ts"))).alias("last_active_ts"),
        F.sum(act.cast("int")).alias("n_active_readings"),
        F.max(F.when(act, F.col("customers_out"))).alias("peak_customers_out"),
        F.max(F.when(act, F.col("pct_out_capped"))).alias("peak_pct_out"),
        # earliest reading that reached the peak
        F.min(
            F.when(act, F.struct((-F.col("customers_out")).alias("neg_co"), F.col("ts").alias("ts")))
        ).alias("peak_struct"),
        F.sum(F.when(act, F.col("customers_out"))).alias("sum_active_customers_out"),
        F.max(F.when(act, F.col("low_coverage").cast("int"))).alias("low_coverage_any"),
        # all readings in the group, for the restoration search
        F.collect_list(F.struct("ts", "customers_out", "next_gap_s")).alias("trail"),
    )
    events = events.withColumn("peak_ts", F.col("peak_struct.ts")).drop("peak_struct")

    # Restoration: first reading after the peak at or below restore_frac x peak,
    # or the end of the last reading before a gap longer than gap_s.
    target = F.col("peak_customers_out") * F.lit(args.restore_frac)
    after_peak = F.filter("trail", lambda r: r["ts"] > F.col("peak_ts"))
    from_peak = F.filter("trail", lambda r: r["ts"] >= F.col("peak_ts"))
    low_ts = F.array_min(F.transform(F.filter(after_peak, lambda r: r["customers_out"] <= target), lambda r: r["ts"]))
    gap_end_ts = F.array_min(
        F.transform(
            F.filter(from_peak, lambda r: r["next_gap_s"].isNull() | (r["next_gap_s"] > F.lit(gap_s))),
            lambda r: r["ts"] + F.lit(int(reading_s)),
        )
    )
    events = (
        events.withColumn("restore_low_ts", low_ts)
        .withColumn("restore_gap_ts", gap_end_ts)
        .withColumn("restored_ts", F.least("restore_low_ts", "restore_gap_ts"))
        .withColumn(
            "restored_by_gap",
            F.col("restore_low_ts").isNull()
            | (F.col("restore_gap_ts").isNotNull() & (F.col("restore_gap_ts") < F.col("restore_low_ts"))),
        )
        .drop("trail")
    )

    h = 3600.0
    events = (
        events.withColumn("end_ts", F.col("last_active_ts") + F.lit(int(reading_s)))
        .withColumn("start_utc", F.col("start_ts").cast("timestamp"))
        .withColumn("end_utc", F.col("end_ts").cast("timestamp"))
        .withColumn("peak_utc", F.col("peak_ts").cast("timestamp"))
        .withColumn("restored_utc", F.col("restored_ts").cast("timestamp"))
        .withColumn("duration_hours", (F.col("end_ts") - F.col("start_ts")) / h)
        .withColumn("hours_to_peak", (F.col("peak_ts") - F.col("start_ts")) / h)
        .withColumn("restoration_hours", (F.col("restored_ts") - F.col("peak_ts")) / h)
        .withColumn("customer_hours", F.col("sum_active_customers_out") * F.lit(reading_s / h))
        .withColumn("low_coverage_any", F.col("low_coverage_any") == 1)
        .withColumn("event_id", F.concat_ws("_", F.col("fips_code"), F.col("start_ts").cast("string")))
        .withColumn("year", F.year("start_utc"))
        .select(
            "event_id", "fips_code", "state", "state_fips", "denominator",
            "start_utc", "end_utc", "peak_utc", "restored_utc",
            "duration_hours", "hours_to_peak", "restoration_hours", "restored_by_gap",
            "n_active_readings", "peak_customers_out", "peak_pct_out", "customer_hours",
            "low_coverage_any", "year",
        )
    )

    # ---- 4. Write --------------------------------------------------------
    out_path = f"{args.out}/outage_events"
    timer.step(
        "build_and_write_events",
        lambda: events.repartition("year", "state_fips").write.mode("overwrite").partitionBy("year").parquet(out_path),
    )

    written = spark.read.parquet(out_path).where(F.col("year").isin(years))
    n_events = timer.step("count_events", written.count)
    n_active = written.agg(F.sum("n_active_readings")).first()[0] or 0

    print(f"readings={n_readings:,} missing_customers_out_dropped={n_missing:,} "
          f"active_readings={n_active:,} events={n_events:,}", flush=True)

    # ---- 5. Small outputs for the deck ------------------------------------
    write_small_csv(
        spark,
        [(run, args.years, "readings", n_readings),
         (run, args.years, "missing_customers_out_dropped", n_missing),
         (run, args.years, "active_readings", n_active),
         (run, args.years, "outage_events", n_events)],
        ["run", "years", "stage", "rows"],
        f"{args.out}/results/phase3_counts/events_{run}",
    )
    write_small_csv(
        spark,
        [(run, args.years, step, secs) for step, secs in timer.rows],
        ["run", "years", "step", "seconds"],
        f"{args.out}/results/benchmarks/phase3/events_{run}",
    )
    spark.stop()


if __name__ == "__main__":
    main()
