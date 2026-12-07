"""Phase 3b: pair storm episodes with outage events (gold layer).

Reads  : <silver>/storms             (storm event x county)
         <silver>/outages            (only to find each state's first outage month)
         <silver>/county_quality     (customer count and denominator_ok per county)
         <out>/outage_events         (written by build_outage_events.py)
Writes : <out>/storm_outage_pairs    (one row per storm episode x county, partitioned by year)
         <out>/results/phase3_counts/pairs_<run>/
         <out>/results/benchmarks/phase3/pairs_<run>/

Pairing rules (defaults, all overridable with flags):
  * Unit = NOAA EPISODE_ID x county_fips, so one storm system with several
    reports in a county counts once.
  * Long episodes are capped at --episode-cap-hours (48 h) from the episode
    start, so unrelated outages days later are not attached.
  * An outage event belongs to the episode when it starts between
    --before-hours (1 h) before the episode start and --after-hours (6 h)
    after the (capped) episode end, in the same county.
  * Episodes that start before the state's first month of outage data, or
    after the outage data ends, are left out: there is no outage record to
    compare with, so they are not "no outage".

Labels (computed only where the county has a reliable customer count):
  * large_outage_2 / _5 / _10 = peak percent out of 2 %, 5 %, 10 % or more
  * restoration_hours = restoration time of the biggest paired outage

Columns starting with leak_ (damage) are for analysis only and must never be
used as model inputs.
"""

import argparse
import time
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--silver", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--years", default="2014-2022")
    p.add_argument("--episode-cap-hours", type=float, default=48.0)
    p.add_argument("--before-hours", type=float, default=1.0)
    p.add_argument("--after-hours", type=float, default=6.0)
    p.add_argument("--run-label", default=None)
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
    spark.createDataFrame(rows, header).coalesce(1).write.mode("overwrite").option("header", True).csv(path)


def to_number(col):
    """First number in a column that may be text (e.g. 'EF2' -> 2.0)."""
    return F.regexp_extract(F.col(col).cast("string"), r"(-?\d+(\.\d+)?)", 1).cast("double")


def main():
    args = parse_args()
    years = parse_years(args.years)
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    spark = (
        SparkSession.builder.appName("phase3_pair_storms")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    timer = Timer()
    h = 3600

    # ---- 1. Where outage data exists --------------------------------------
    outages = spark.read.parquet(f"{args.silver}/outages").select("fips_code", "run_start_time")
    state_start = outages.groupBy(F.substring("fips_code", 1, 2).alias("st")).agg(
        F.date_trunc("month", F.min("run_start_time")).alias("state_data_start")
    )
    data_end = timer.step("find_outage_data_range", lambda: outages.agg(F.max("run_start_time")).first()[0])
    print(f"outage data ends at {data_end}", flush=True)

    # ---- 2. Storm episodes per county ------------------------------------
    storms = spark.read.parquet(f"{args.silver}/storms")
    storms = storms.where(F.year("begin_utc").isin(years))  # filter on time, not folder name

    first_by_time = lambda c: F.min(F.struct(F.col("begin_utc"), F.col(c).alias("v")))["v"]
    episodes = storms.groupBy("EPISODE_ID", "county_fips").agg(
        F.min("begin_utc").alias("ep_start_utc"),
        F.max("end_utc").alias("ep_end_raw_utc"),
        F.array_sort(F.collect_set("EVENT_TYPE")).alias("event_types"),
        F.countDistinct("EVENT_ID").alias("n_noaa_events"),
        F.max(to_number("wind_kts")).alias("max_wind_kts"),
        F.max(to_number("hail_in")).alias("max_hail_in"),
        F.max(to_number("tor_ef")).alias("max_tor_ef"),
        F.max(to_number("TOR_LENGTH")).alias("max_tor_length"),
        F.max(to_number("TOR_WIDTH")).alias("max_tor_width"),
        first_by_time("begin_local_hour").alias("begin_local_hour"),
        first_by_time("begin_local_month").alias("begin_local_month"),
        F.max((F.col("cz_type") == "Z").cast("int")).alias("any_zone_filed"),
        F.sum("damage_property_usd").alias("leak_damage_property_usd"),
    )
    cap = args.episode_cap_hours * h
    episodes = (
        episodes.withColumn("st", F.substring("county_fips", 1, 2))
        .withColumn("episode_hours_raw", (F.col("ep_end_raw_utc").cast("long") - F.col("ep_start_utc").cast("long")) / h)
        .withColumn(
            "ep_end_utc",
            F.least(F.col("ep_end_raw_utc"), (F.col("ep_start_utc").cast("long") + F.lit(int(cap))).cast("timestamp")),
        )
        .withColumn("long_episode", F.col("episode_hours_raw") > args.episode_cap_hours)
        .withColumn("pair_id", F.concat_ws("_", F.col("EPISODE_ID").cast("string"), F.col("county_fips")))
    )
    n_episodes_all = timer.step("count_episodes", episodes.count)

    # Keep only episodes inside the outage record for their state.
    episodes = episodes.join(state_start, "st", "left").where(
        F.col("state_data_start").isNotNull()
        & (F.col("ep_start_utc") >= F.col("state_data_start"))
        & (F.col("ep_start_utc") <= F.lit(data_end))
    )

    # ---- 3. Pair with outage events --------------------------------------
    events = (
        spark.read.parquet(f"{args.out}/outage_events")
        .where(F.col("year").isin(sorted(set(years) | {y + 1 for y in years})))
        .select("event_id", "fips_code", "start_utc", "peak_pct_out", "peak_customers_out",
                "customer_hours", "restoration_hours", "restored_by_gap", "duration_hours",
                "low_coverage_any")
    )
    ep = episodes.select("pair_id", "county_fips", "ep_start_utc", "ep_end_utc")
    lo = (F.col("ep_start_utc").cast("long") - F.lit(int(args.before_hours * h))).cast("timestamp")
    hi = (F.col("ep_end_utc").cast("long") + F.lit(int(args.after_hours * h))).cast("timestamp")
    matched = ep.join(
        events,
        (events["fips_code"] == ep["county_fips"]) & (events["start_utc"] >= lo) & (events["start_utc"] <= hi),
        "inner",
    )
    biggest = F.max(F.struct("peak_pct_out", "peak_customers_out", "restoration_hours", "restored_by_gap",
                             "duration_hours", "low_coverage_any"))
    paired = matched.groupBy("pair_id").agg(
        F.count("event_id").alias("n_outage_events"),
        F.sum("customer_hours").alias("customer_hours"),
        F.min((F.col("start_utc").cast("long") - F.col("ep_start_utc").cast("long")) / h).alias("hours_to_first_outage"),
        biggest.alias("big"),
    ).select(
        "pair_id", "n_outage_events", "customer_hours", "hours_to_first_outage",
        F.col("big.peak_pct_out").alias("peak_pct_out"),
        F.col("big.peak_customers_out").alias("peak_customers_out"),
        F.col("big.restoration_hours").alias("restoration_hours"),
        F.col("big.restored_by_gap").alias("restored_by_gap"),
        F.col("big.duration_hours").alias("outage_duration_hours"),
        F.col("big.low_coverage_any").alias("outage_low_coverage"),
    )

    # ---- 4. Labels -------------------------------------------------------
    quality = spark.read.parquet(f"{args.silver}/county_quality")
    key = "fips_code" if "fips_code" in quality.columns else "county_fips"
    quality = quality.select(
        F.col(key).alias("county_fips"),
        F.col("denominator").alias("county_customers"),
        F.col("denominator_ok").alias("label_ok"),
    )

    pairs = (
        episodes.join(paired, "pair_id", "left")
        .join(quality, "county_fips", "left")
        .withColumn("n_outage_events", F.coalesce("n_outage_events", F.lit(0)))
        .withColumn("customer_hours", F.coalesce("customer_hours", F.lit(0.0)))
        .withColumn("peak_pct_out", F.coalesce("peak_pct_out", F.lit(0.0)))
        .withColumn("peak_customers_out", F.coalesce("peak_customers_out", F.lit(0)))
        .withColumn("label_ok", F.coalesce("label_ok", F.lit(False)))
        .withColumn("is_puerto_rico", F.col("st") == "72")
    )
    for pct in (2, 5, 10):
        pairs = pairs.withColumn(
            f"large_outage_{pct}",
            F.when(F.col("label_ok"), (F.col("peak_pct_out") >= pct / 100.0).cast("int")),
        )
    pairs = pairs.withColumn(
        "restoration_label_hours",
        F.when(F.col("label_ok") & (F.col("n_outage_events") > 0), F.col("restoration_hours")),
    ).withColumn("year", F.year("ep_start_utc"))

    out_path = f"{args.out}/storm_outage_pairs"
    timer.step(
        "pair_and_write",
        lambda: pairs.repartition("year").write.mode("overwrite").partitionBy("year").parquet(out_path),
    )

    # ---- 5. Counts for the deck ------------------------------------------
    written = spark.read.parquet(out_path).where(F.col("year").isin(years))
    stats = timer.step(
        "count_pairs",
        lambda: written.agg(
            F.count("*").alias("pairs"),
            F.sum((F.col("n_outage_events") > 0).cast("int")).alias("pairs_with_outage"),
            F.sum(F.col("label_ok").cast("int")).alias("pairs_label_ok"),
            F.sum("large_outage_5").alias("large_outage_5_positives"),
            F.sum(F.col("long_episode").cast("int")).alias("long_episodes_capped"),
        ).first().asDict(),
    )
    print(f"episodes_before_coverage_filter={n_episodes_all:,} {stats}", flush=True)

    rows = [(run, args.years, "episode_county_rows_before_filter", int(n_episodes_all))]
    rows += [(run, args.years, k, int(v or 0)) for k, v in stats.items()]
    write_small_csv(spark, rows, ["run", "years", "stage", "rows"], f"{args.out}/results/phase3_counts/pairs_{run}")
    write_small_csv(
        spark,
        [(run, args.years, s, t) for s, t in timer.rows],
        ["run", "years", "step", "seconds"],
        f"{args.out}/results/benchmarks/phase3/pairs_{run}",
    )
    spark.stop()


if __name__ == "__main__":
    main()
