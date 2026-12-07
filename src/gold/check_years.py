"""Phase 3 diagnostic: why do outage counts jump in 2018-2021?

Reads  : <silver>/outages  (read only)
Writes : <out>/results/phase3_checks/years_<run>/<table>/  (small CSVs)

Prints, per year:
  1. Reporting volume   - readings, counties, readings per county per day,
                          typical minutes between readings
  2. Customer counts    - median denominator per county, total customers out,
                          share of readings at >=1 % and >=5 % out
  3. Data-quality flags - share denominator_ok, stale_map, low_coverage
  4. Denominator source - which source the percent was computed from
  5. Coverage source    - (if the column exists)
  6. Same counties only - counties that report in every year 2015-2022, so a
                          change in the county list cannot explain the jump
"""

import argparse
from datetime import datetime, timezone

from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--silver", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--run-label", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spark = (
        SparkSession.builder.appName("phase3_check_years")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    check_dir = f"{args.out}/results/phase3_checks/years_{run}"

    o = spark.read.parquet(f"{args.silver}/outages")
    cols = set(o.columns)
    o = o.withColumn("day", F.to_date("run_start_time"))

    def report(title, df, name):
        print(f"\n===== {title} =====", flush=True)
        df.show(60, truncate=False)
        df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{check_dir}/{name}")

    def pct(cond):
        return F.round(100.0 * F.avg(cond.cast("int")), 2)

    # 1. Reporting volume
    vol = [
        F.count("*").alias("readings"),
        F.countDistinct("fips_code").alias("counties"),
        F.countDistinct("fips_code", "day").alias("county_days"),
    ]
    if "mins_since_prev" in cols:
        vol.append(F.expr("percentile_approx(mins_since_prev, 0.5)").alias("median_mins_between"))
    t1 = o.groupBy("year").agg(*vol).withColumn(
        "readings_per_county_day", F.round(F.col("readings") / F.col("county_days"), 1)
    ).orderBy("year")
    report("1. Reporting volume", t1, "volume")

    # 2. Customer counts and how often counties cross 1 % / 5 %
    county_year = o.groupBy("year", "fips_code").agg(F.expr("percentile_approx(denominator, 0.5)").alias("den"))
    den = county_year.groupBy("year").agg(
        F.expr("percentile_approx(den, 0.5)").alias("median_county_denominator"),
        F.round(F.sum("den") / 1e6, 1).alias("sum_county_denominators_millions"),
    )
    t2 = (
        o.groupBy("year")
        .agg(
            F.round(F.expr("percentile_approx(customers_out, 0.5)"), 0).alias("median_customers_out"),
            pct(F.col("pct_out_capped") >= 0.01).alias("pct_readings_ge_1pct"),
            pct(F.col("pct_out_capped") >= 0.05).alias("pct_readings_ge_5pct"),
        )
        .join(den, "year")
        .orderBy("year")
    )
    report("2. Customer counts", t2, "customers")

    # 3. Quality flags
    flags = [pct(F.coalesce(F.col("denominator_ok"), F.lit(False))).alias("pct_denominator_ok")]
    for c in ("stale_map", "low_coverage", "pct_out_over_100"):
        if c in cols:
            flags.append(pct(F.coalesce(F.col(c), F.lit(False))).alias(f"pct_{c}"))
    report("3. Data-quality flags", o.groupBy("year").agg(*flags).orderBy("year"), "flags")

    # 4 and 5. Sources, as % of each year's readings
    for i, c in ((4, "denominator_source"), (5, "coverage_source")):
        if c in cols:
            t = (
                o.groupBy("year", F.coalesce(F.col(c).cast("string"), F.lit("(null)")).alias(c))
                .count()
                .groupBy("year")
                .pivot(c)
                .sum("count")
                .orderBy("year")
            )
            values = [x for x in t.columns if x != "year"]
            t = t.withColumn("_total", sum(F.coalesce(F.col(f"`{v}`"), F.lit(0)) for v in values))
            for v in values:
                t = t.withColumn(v, F.round(100.0 * F.coalesce(F.col(f"`{v}`"), F.lit(0)) / F.col("_total"), 1))
            t = t.drop("_total")
            report(f"{i}. {c} (% of readings)", t, c)
        else:
            print(f"\n===== {i}. {c}: column not in silver, skipped =====", flush=True)

    # 6. Same counties every year 2015-2022
    steady = (
        o.where(F.col("year").between(2015, 2022))
        .groupBy("fips_code").agg(F.countDistinct("year").alias("n_years"))
        .where(F.col("n_years") == 8).select("fips_code")
    )
    n_steady = steady.count()
    t6 = (
        o.join(steady, "fips_code")
        .groupBy("year")
        .agg(
            F.count("*").alias("readings"),
            pct(F.col("pct_out_capped") >= 0.01).alias("pct_readings_ge_1pct"),
            pct(F.col("pct_out_capped") >= 0.05).alias("pct_readings_ge_5pct"),
        )
        .orderBy("year")
    )
    report(f"6. Only the {n_steady:,} counties that report in every year 2015-2022", t6, "steady_counties")

    print(f"\nchecks saved to {check_dir}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
