"""Phase 3 diagnostic: which counties drive the 2018-2021 jump in readings at >=5 % out?

Reads  : <silver>/outages  (read only, years 2015-2022)
Writes : <out>/results/phase3_checks/counties_<run>/<table>/  (small CSVs)

Prints:
  1. Per year: readings at >=5 %, and how often a reading repeats the previous
     reading's customers_out exactly (a frozen feed repeats the same number)
  2. Per year: share of all >=5 % readings that come from the top 20 / top 100
     counties (high share = a few counties, not the weather everywhere)
  3. The 30 county-years with the most >=5 % readings, with how much of the
     year they spent there and how many distinct outage numbers they reported
"""

import argparse
from datetime import datetime, timezone

from pyspark.sql import SparkSession, Window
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
        SparkSession.builder.appName("phase3_check_counties")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    check_dir = f"{args.out}/results/phase3_checks/counties_{run}"

    def report(title, df, name, n=60):
        print(f"\n===== {title} =====", flush=True)
        df.show(n, truncate=False)
        df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{check_dir}/{name}")

    o = (
        spark.read.parquet(f"{args.silver}/outages")
        .where(F.col("year").between(2015, 2022))
        .select("fips_code", "state", "year", "run_start_time", "customers_out", "pct_out_capped")
    )
    w = Window.partitionBy("fips_code").orderBy("run_start_time")
    o = o.withColumn("repeat", (F.col("customers_out") == F.lag("customers_out").over(w)).cast("int"))
    o = o.withColumn("ge5", (F.col("pct_out_capped") >= 0.05).cast("int")).cache()

    # 1. Repeats
    t1 = (
        o.groupBy("year")
        .agg(
            F.count("*").alias("readings"),
            F.sum("ge5").alias("readings_ge5"),
            F.round(100.0 * F.avg("repeat"), 1).alias("pct_repeat_all"),
            F.round(100.0 * F.sum(F.col("repeat") * F.col("ge5")) / F.sum("ge5"), 1).alias("pct_repeat_ge5"),
        )
        .orderBy("year")
    )
    report("1. Repeated outage numbers", t1, "repeats")

    # County-year summary
    cy = (
        o.groupBy("year", "fips_code", "state")
        .agg(
            F.count("*").alias("readings"),
            F.sum("ge5").alias("readings_ge5"),
            F.round(F.avg(F.when(F.col("ge5") == 1, F.col("pct_out_capped"))) * 100, 1).alias("avg_pct_when_ge5"),
            F.approx_count_distinct(F.when(F.col("ge5") == 1, F.col("customers_out"))).alias("distinct_values_ge5"),
            F.round(100.0 * F.sum(F.col("repeat") * F.col("ge5")) / F.sum("ge5"), 1).alias("pct_repeat_ge5"),
        )
        .where(F.col("readings_ge5") > 0)
        .withColumn("days_ge5", F.round(F.col("readings_ge5") / 96.0, 1))
        .withColumn("pct_of_readings_ge5", F.round(100.0 * F.col("readings_ge5") / F.col("readings"), 1))
        .cache()
    )

    # 2. Concentration
    rank = Window.partitionBy("year").orderBy(F.desc("readings_ge5"))
    ranked = cy.withColumn("rk", F.row_number().over(rank))
    t2 = (
        ranked.groupBy("year")
        .agg(
            F.count("*").alias("counties_with_ge5"),
            F.sum("readings_ge5").alias("readings_ge5"),
            F.round(100.0 * F.sum(F.when(F.col("rk") <= 20, F.col("readings_ge5"))) / F.sum("readings_ge5"), 1)
            .alias("pct_from_top20"),
            F.round(100.0 * F.sum(F.when(F.col("rk") <= 100, F.col("readings_ge5"))) / F.sum("readings_ge5"), 1)
            .alias("pct_from_top100"),
        )
        .orderBy("year")
    )
    report("2. How concentrated the >=5 % readings are", t2, "concentration")

    # 3. Worst county-years
    t3 = cy.orderBy(F.desc("readings_ge5")).select(
        "year", "fips_code", "state", "readings_ge5", "days_ge5", "pct_of_readings_ge5",
        "avg_pct_when_ge5", "distinct_values_ge5", "pct_repeat_ge5",
    ).limit(30)
    report("3. The 30 county-years with the most >=5 % readings", t3, "top_county_years")

    print(f"\nchecks saved to {check_dir}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
