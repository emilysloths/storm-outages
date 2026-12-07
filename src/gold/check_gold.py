"""Phase 3 sanity check: read the two gold tables and print a short report.

Reads  : <out>/outage_events, <out>/storm_outage_pairs
Writes : <out>/results/phase3_checks/<run>/<table>/   (small CSVs, one per table)

Prints:
  1. Per-year counts for events and pairs, and the large-outage (5 %) rate
  2. Large-outage rate by county size (customers served)
  3. Large-outage rate by NOAA event type (top 12 types by pair count)
  4. Shared outages: outage events attached to more than one storm episode
     in the same county (matters for the grouped train/test split)
  5. Restoration-hours label: how many, median, 90th percentile, max

--silver is accepted (and ignored) so the job runs through scripts/submit.sh.
"""

import argparse
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--silver", default=None)
    p.add_argument("--out", required=True)
    p.add_argument("--before-hours", type=float, default=1.0)  # must match pair_storms.py
    p.add_argument("--after-hours", type=float, default=6.0)   # must match pair_storms.py
    p.add_argument("--run-label", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spark = (
        SparkSession.builder.appName("phase3_check_gold")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    h = 3600
    check_dir = f"{args.out}/results/phase3_checks/{run}"

    events = spark.read.parquet(f"{args.out}/outage_events")
    pairs = spark.read.parquet(f"{args.out}/storm_outage_pairs").cache()
    usable = pairs.where(F.col("label_ok"))

    def rate(num, den):
        return F.round(100.0 * num / den, 1)

    def report(title, df, name):
        print(f"\n===== {title} =====", flush=True)
        df.show(50, truncate=False)
        df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{check_dir}/{name}")

    # 1. Per year
    ev_year = events.groupBy("year").agg(F.count("*").alias("outage_events"))
    pr_year = pairs.groupBy("year").agg(
        F.count("*").alias("pairs"),
        F.sum((F.col("n_outage_events") > 0).cast("int")).alias("with_outage"),
        F.sum(F.col("label_ok").cast("int")).alias("label_ok"),
        F.sum("large_outage_5").alias("large_5"),
    ).withColumn("large_5_pct", rate(F.col("large_5"), F.col("label_ok")))
    report("1. Per year", ev_year.join(pr_year, "year", "full").orderBy("year"), "per_year")

    # 2. County size
    size = (
        F.when(F.col("county_customers") < 5000, "1: <5k")
        .when(F.col("county_customers") < 20000, "2: 5k-20k")
        .when(F.col("county_customers") < 100000, "3: 20k-100k")
        .otherwise("4: 100k+")
    )
    by_size = usable.groupBy(size.alias("county_customers")).agg(
        F.count("*").alias("pairs"), F.sum("large_outage_5").alias("large_5")
    ).withColumn("large_5_pct", rate(F.col("large_5"), F.col("pairs"))).orderBy("county_customers")
    report("2. Large-outage rate by county size", by_size, "by_county_size")

    # 3. Event type (a pair with several types counts under each)
    by_type = (
        usable.select(F.explode("event_types").alias("event_type"), "large_outage_5")
        .groupBy("event_type")
        .agg(F.count("*").alias("pairs"), F.sum("large_outage_5").alias("large_5"))
        .withColumn("large_5_pct", rate(F.col("large_5"), F.col("pairs")))
        .orderBy(F.desc("pairs"))
        .limit(12)
    )
    report("3. Large-outage rate by event type (top 12)", by_type, "by_event_type")

    # 4. Outage events attached to more than one episode
    ep = pairs.select("pair_id", "EPISODE_ID", "county_fips", "ep_start_utc", "ep_end_utc", "large_outage_5")
    ev = events.select("event_id", "fips_code", "start_utc")
    lo = (F.col("ep_start_utc").cast("long") - F.lit(int(args.before_hours * h))).cast("timestamp")
    hi = (F.col("ep_end_utc").cast("long") + F.lit(int(args.after_hours * h))).cast("timestamp")
    m = ep.join(ev, (ev["fips_code"] == ep["county_fips"]) & (ev["start_utc"] >= lo) & (ev["start_utc"] <= hi))
    per_event = m.groupBy("event_id").agg(F.countDistinct("EPISODE_ID").alias("n_episodes"))
    shared_ids = per_event.where(F.col("n_episodes") > 1).select("event_id")
    shared_pairs = m.join(shared_ids, "event_id").select("pair_id").distinct()
    flagged = pairs.join(shared_pairs.withColumn("shares_outage", F.lit(1)), "pair_id", "left")
    sharing = spark.createDataFrame(
        [
            ("outage_events_matched_to_any_episode", per_event.count()),
            ("outage_events_matched_to_2plus_episodes", shared_ids.count()),
            ("pairs_with_outage", pairs.where(F.col("n_outage_events") > 0).count()),
            ("pairs_sharing_an_outage", shared_pairs.count()),
            ("large_5_pairs", usable.where(F.col("large_outage_5") == 1).count()),
            ("large_5_pairs_sharing_an_outage",
             flagged.where((F.col("large_outage_5") == 1) & (F.col("shares_outage") == 1)).count()),
        ],
        ["check", "count"],
    )
    report("4. Outages shared by more than one storm episode", sharing, "shared_outages")

    # 5. Restoration label
    rest = usable.where(F.col("restoration_label_hours").isNotNull())
    rest_stats = rest.agg(
        F.count("*").alias("pairs_with_label"),
        F.round(F.expr("percentile_approx(restoration_label_hours, 0.5)"), 2).alias("median_h"),
        F.round(F.expr("percentile_approx(restoration_label_hours, 0.9)"), 2).alias("p90_h"),
        F.round(F.max("restoration_label_hours"), 1).alias("max_h"),
        F.round(100.0 * F.avg(F.col("restored_by_gap").cast("int")), 1).alias("restored_by_gap_pct"),
    )
    report("5. Restoration-hours label", rest_stats, "restoration")

    print(f"\nchecks saved to {check_dir}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
