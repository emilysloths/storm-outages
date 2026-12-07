"""Phase 3 diagnostic: look inside the suspicious >=5 % readings.

Reads  : <silver>/outages  (read only)
Writes : <out>/results/phase3_checks/sample_<run>/<table>/  (small CSVs)

Prints:
  1. Per year, the readings at >=5 % split into: customers_out missing,
     >=90 % out, from counties with denominator_ok = false, and the rest
  2. For one county-year (--fips / --year, default 26119 in 2018),
     the most common customers_out values among its >=5 % readings
  3. 25 raw rows from that county-year, in time order
"""

import argparse
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--silver", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--fips", default="26119")
    p.add_argument("--year", type=int, default=2018)
    p.add_argument("--run-label", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spark = (
        SparkSession.builder.appName("phase3_check_sample")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    check_dir = f"{args.out}/results/phase3_checks/sample_{run}"

    def report(title, df, name, n=60):
        print(f"\n===== {title} =====", flush=True)
        df.show(n, truncate=False)
        df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{check_dir}/{name}")

    o = spark.read.parquet(f"{args.silver}/outages")
    ge5 = o.where(F.col("pct_out_capped") >= 0.05)

    # 1. What the >=5 % readings are made of
    missing = F.col("customers_out").isNull()
    bad_den = ~F.coalesce(F.col("denominator_ok"), F.lit(False))
    near_full = F.col("pct_out_capped") >= 0.9
    t1 = (
        ge5.groupBy("year")
        .agg(
            F.count("*").alias("readings_ge5"),
            F.sum(missing.cast("int")).alias("customers_out_missing"),
            F.sum(bad_den.cast("int")).alias("denominator_not_ok"),
            F.sum((near_full & ~missing & ~bad_den).cast("int")).alias("ge90pct_otherwise_ok"),
            F.sum((~near_full & ~missing & ~bad_den).cast("int")).alias("rest_5_to_90pct"),
        )
        .orderBy("year")
    )
    report("1. What the >=5 % readings are made of", t1, "breakdown")

    # 2 and 3. One county-year up close
    one = o.where((F.col("year") == args.year) & (F.col("fips_code") == args.fips))
    one_ge5 = one.where(F.col("pct_out_capped") >= 0.05)
    t2 = (
        one_ge5.groupBy(F.col("customers_out").cast("string").alias("customers_out"), "denominator")
        .agg(F.count("*").alias("readings"), F.round(F.avg("pct_out" if "pct_out" in o.columns else "pct_out_capped"), 3).alias("avg_pct_out"))
        .orderBy(F.desc("readings"))
        .limit(10)
    )
    report(f"2. Most common values, county {args.fips} in {args.year} (>=5 % readings)", t2, "top_values")

    keep = [c for c in ("run_start_time", "customers_out", "denominator", "denominator_source",
                        "pct_out", "pct_out_capped", "mins_since_prev", "run_hours", "stale_map")
            if c in o.columns]
    t3 = one_ge5.select(*keep).orderBy("run_start_time").limit(25)
    report(f"3. First 25 >=5 % readings, county {args.fips} in {args.year}", t3, "rows", n=25)

    print(f"\nchecks saved to {check_dir}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
