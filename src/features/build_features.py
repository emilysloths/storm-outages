"""Phase 4a: build the model table and the train / validation / test split.

Reads  : <out>/storm_outage_pairs, <out>/outage_events   (gold)
Writes : <out>/model_table                               (one row per storm x county)
         <out>/results/phase4/features_<run>/split_summary/

Rows kept: label_ok = true and not Puerto Rico.

Features (all start with f_; only things known when the storm starts):
  storm size   - number of NOAA reports, max wind, hail, tornado EF / length / width,
                 has_* flags for whether each measure was reported
  storm type   - one 0/1 flag per common NOAA event type, plus f_type_other
  timing       - local hour and month, also as sin/cos so 23:00 sits next to 00:00
  episode      - NOAA episode length in hours (capped at 48), long-episode flag,
                 any zone-filed report
  county       - log of customers served, state (f_cat_st, one-hot in training)
Never used: damage, outage columns, anything measured after the storm.

Labels:
  label_a      = large_outage_5 (peak >= 5 % of customers out)
  label_b_log  = log(1 + restoration hours); only where an outage happened and
                 the recovery was seen in the data (restored_by_gap = false)

Split (random, as the professor asked, but grouped):
  * group = NOAA episode; episodes that share an outage event are merged into
    one group, so one outage never sits in two splits
  * groups are shuffled with a fixed seed, separately for groups with and
    without a large outage (stratified), then cut 70 / 15 / 15
"""

import argparse
from datetime import datetime, timezone

from pyspark.sql import SparkSession, Window
from pyspark.sql import functions as F

EVENT_TYPES = [
    "Thunderstorm Wind", "Hail", "Winter Weather", "Winter Storm", "High Wind",
    "Flash Flood", "Flood", "Heavy Snow", "Tornado", "Strong Wind", "Heavy Rain",
    "Wildfire", "Ice Storm", "Blizzard", "Tropical Storm", "Hurricane",
    "Tropical Depression", "Lightning", "Extreme Cold/Wind Chill", "Cold/Wind Chill",
    "Excessive Heat", "Heat", "Storm Surge/Tide", "Coastal Flood", "Lake-Effect Snow",
    "Frost/Freeze", "Dense Fog", "Drought",
]


def slug(text):
    return "".join(c.lower() if c.isalnum() else "_" for c in text).strip("_").replace("__", "_")


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--silver", default=None)  # accepted so scripts/submit.sh works; not used
    p.add_argument("--out", required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--train-frac", type=float, default=0.70)
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--before-hours", type=float, default=1.0)  # must match pair_storms.py
    p.add_argument("--after-hours", type=float, default=6.0)   # must match pair_storms.py
    p.add_argument("--run-label", default=None)
    return p.parse_args()


def merge_groups(edge_lists):
    """Union-find: episodes that share an outage end up with the same root."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for eps in edge_lists:
        eps = [str(e) for e in eps]
        for e in eps[1:]:
            a, b = find(eps[0]), find(e)
            if a != b:
                parent[max(a, b)] = min(a, b)
    return {x: find(x) for x in parent}


def main():
    args = parse_args()
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spark = (
        SparkSession.builder.appName("phase4_build_features")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    h = 3600

    pairs = spark.read.parquet(f"{args.out}/storm_outage_pairs")
    rows = pairs.where(F.col("label_ok") & ~F.coalesce(F.col("is_puerto_rico"), F.lit(False)))

    # ---- 1. Features ----------------------------------------------------
    def num(c):
        return F.coalesce(F.col(c).cast("double"), F.lit(0.0))

    def has(c):
        return F.col(c).isNotNull().cast("double")

    feats = [
        F.col("pair_id"), F.col("EPISODE_ID"), F.col("county_fips"), F.col("year"),
        F.col("st").alias("f_cat_st"),
        F.col("n_noaa_events").cast("double").alias("f_n_noaa_events"),
        num("max_wind_kts").alias("f_max_wind_kts"), has("max_wind_kts").alias("f_has_wind"),
        num("max_hail_in").alias("f_max_hail_in"), has("max_hail_in").alias("f_has_hail"),
        num("max_tor_ef").alias("f_max_tor_ef"), has("max_tor_ef").alias("f_has_tor_ef"),
        num("max_tor_length").alias("f_max_tor_length"),
        num("max_tor_width").alias("f_max_tor_width"),
        num("begin_local_hour").alias("f_local_hour"),
        num("begin_local_month").alias("f_local_month"),
        F.sin(2 * 3.141592653589793 * num("begin_local_hour") / 24).alias("f_hour_sin"),
        F.cos(2 * 3.141592653589793 * num("begin_local_hour") / 24).alias("f_hour_cos"),
        F.sin(2 * 3.141592653589793 * num("begin_local_month") / 12).alias("f_month_sin"),
        F.cos(2 * 3.141592653589793 * num("begin_local_month") / 12).alias("f_month_cos"),
        F.least(num("episode_hours_raw"), F.lit(48.0)).alias("f_episode_hours"),
        F.coalesce(F.col("long_episode"), F.lit(False)).cast("double").alias("f_long_episode"),
        num("any_zone_filed").alias("f_any_zone_filed"),
        F.log1p(num("county_customers")).alias("f_log_customers"),
    ]
    known = F.array(*[F.lit(t) for t in EVENT_TYPES])
    for t in EVENT_TYPES:
        feats.append(F.array_contains("event_types", t).cast("double").alias(f"f_type_{slug(t)}"))
    feats.append(
        (F.size(F.array_except(F.col("event_types"), known)) > 0).cast("double").alias("f_type_other")
    )
    feats += [
        F.col("large_outage_5").cast("double").alias("label_a"),
        F.when(
            (F.col("n_outage_events") > 0)
            # null here means "no data gap found, recovery seen" (older gold runs), so treat as False
            & ~F.coalesce(F.col("restored_by_gap"), F.lit(False))
            & F.col("restoration_label_hours").isNotNull(),
            F.log1p(F.col("restoration_label_hours")),
        ).alias("label_b_log"),
        F.col("restored_by_gap").alias("info_restored_by_gap"),  # info only, never a feature
    ]
    table = rows.select(*feats)

    # ---- 2. Groups: merge episodes that share an outage ------------------
    ev = spark.read.parquet(f"{args.out}/outage_events").select("event_id", "fips_code", "start_utc")
    ep = pairs.select("EPISODE_ID", "county_fips", "ep_start_utc", "ep_end_utc")
    lo = (F.col("ep_start_utc").cast("long") - F.lit(int(args.before_hours * h))).cast("timestamp")
    hi = (F.col("ep_end_utc").cast("long") + F.lit(int(args.after_hours * h))).cast("timestamp")
    shared = (
        ep.join(ev, (ev["fips_code"] == ep["county_fips"]) & (ev["start_utc"] >= lo) & (ev["start_utc"] <= hi))
        .groupBy("event_id")
        .agg(F.collect_set("EPISODE_ID").alias("eps"))
        .where(F.size("eps") > 1)
        .select("eps")
        .collect()
    )
    roots = merge_groups([r["eps"] for r in shared])
    print(f"outage events shared by 2+ episodes: {len(shared):,}; episodes merged: {len(roots):,}", flush=True)
    if roots:
        root_df = spark.createDataFrame(list(roots.items()), ["ep_str", "root"])
        table = table.withColumn("ep_str", F.col("EPISODE_ID").cast("string")).join(
            F.broadcast(root_df), "ep_str", "left"
        )
        table = table.withColumn("group_id", F.coalesce("root", "ep_str")).drop("ep_str", "root")
    else:
        table = table.withColumn("group_id", F.col("EPISODE_ID").cast("string"))

    # ---- 3. Stratified, grouped random split -----------------------------
    groups = table.groupBy("group_id").agg(F.max("label_a").alias("group_pos"))
    groups = groups.withColumn("shuffle", F.xxhash64("group_id", F.lit(args.seed)))
    rank = Window.partitionBy("group_pos").orderBy("shuffle", "group_id")
    groups = groups.withColumn("r", F.percent_rank().over(rank))
    groups = groups.withColumn(
        "split",
        F.when(F.col("r") < args.train_frac, "train")
        .when(F.col("r") < args.train_frac + args.val_frac, "val")
        .otherwise("test"),
    ).select("group_id", "split")
    table = table.join(groups, "group_id")

    out_path = f"{args.out}/model_table"
    table.repartition(8).write.mode("overwrite").parquet(out_path)

    # ---- 4. Summary -------------------------------------------------------
    t = spark.read.parquet(out_path)
    n_feats = len([c for c in t.columns if c.startswith("f_")])
    summary = (
        t.groupBy("split")
        .agg(
            F.count("*").alias("rows"),
            F.countDistinct("group_id").alias("groups"),
            F.sum("label_a").cast("long").alias("large_5"),
            F.round(100.0 * F.avg("label_a"), 2).alias("large_5_pct"),
            F.count("label_b_log").alias("task_b_rows"),
        )
        .orderBy("split")
    )
    print(f"\n===== model_table: {t.count():,} rows, {n_feats} feature columns =====", flush=True)
    summary.show(truncate=False)
    leak = t.groupBy("group_id").agg(F.countDistinct("split").alias("n")).where("n > 1").count()
    print(f"groups found in more than one split (must be 0): {leak}", flush=True)
    summary.coalesce(1).write.mode("overwrite").option("header", True).csv(
        f"{args.out}/results/phase4/features_{run}/split_summary"
    )
    spark.stop()


if __name__ == "__main__":
    main()
