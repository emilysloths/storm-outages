"""Phase 4c: Task B - once a storm has caused an outage, how many hours until power is back?

Reads  : <out>/model_table                 (rows with label_b_log: an outage happened and
                                            its recovery was seen in the data)
Writes : <out>/results/phase4/task_b_<run>/{metrics,per_year,importance,timings}/
         <out>/models/task_b_<run>/<best model>/

Target : log(1 + hours), because restoration times are very skewed
         (median about 4 h, a few last weeks). Errors are reported back in hours.
Models : baseline (training median), Linear Regression, Random Forest,
         Gradient-Boosted Trees (Spark MLlib). Small grid each, picked by RMSE
         on validation; test used once at the end.
"""

import argparse
import time
from datetime import datetime, timezone

from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.regression import GBTRegressor, LinearRegression, RandomForestRegressor
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--silver", default=None)  # accepted so scripts/submit.sh works; not used
    p.add_argument("--out", required=True)
    p.add_argument("--models", default="lr,rf,gbt")
    p.add_argument("--quick", action="store_true", help="one setting per model (for testing)")
    p.add_argument("--best", action="store_true", help="only the best setting found in the full run (for scaling tests)")
    p.add_argument("--drop-features", default="", help="comma-separated f_ columns to leave out (ablation)")
    p.add_argument("--train-frac", type=float, default=1.0, help="share of training rows to use (scale-up test)")
    p.add_argument("--run-label", default=None)
    return p.parse_args()


def grids(quick, best=False):
    if best:
        return {
            "lr": [dict(regParam=0.0, elasticNetParam=0.0)],
            "rf": [dict(numTrees=150, maxDepth=12)],
            "gbt": [dict(maxIter=100, maxDepth=4, stepSize=0.1)],
        }
    if quick:
        return {
            "lr": [dict(regParam=0.01, elasticNetParam=0.0)],
            "rf": [dict(numTrees=50, maxDepth=8)],
            "gbt": [dict(maxIter=30, maxDepth=4, stepSize=0.1)],
        }
    return {
        "lr": [dict(regParam=r, elasticNetParam=0.0) for r in (0.0, 0.01, 0.1)],
        "rf": [dict(numTrees=150, maxDepth=d) for d in (8, 12)],
        "gbt": [dict(maxIter=100, maxDepth=d, stepSize=0.1) for d in (4, 6)],
    }


def make_model(name, params):
    if name == "lr":
        return LinearRegression(featuresCol="x_scaled", labelCol="label_b_log", maxIter=100, **params)
    if name == "rf":
        return RandomForestRegressor(featuresCol="x", labelCol="label_b_log", seed=42,
                                     subsamplingRate=0.8, **params)
    return GBTRegressor(featuresCol="x", labelCol="label_b_log", seed=42, **params)


def scores(df):
    """df has label_b_log and pred (both log scale)."""
    ev = lambda m: RegressionEvaluator(labelCol="label_b_log", predictionCol="pred", metricName=m).evaluate(df)
    hours = df.select(
        F.abs(F.expm1("pred") - F.expm1("label_b_log")).alias("ae_h"),
    )
    s = hours.agg(F.avg("ae_h").alias("mae"), F.expr("percentile_approx(ae_h, 0.5)").alias("medae")).first()
    return dict(rmse_log=ev("rmse"), r2_log=ev("r2"), mae_hours=s["mae"], median_ae_hours=s["medae"])


def main():
    args = parse_args()
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spark = (
        SparkSession.builder.appName("phase4_train_task_b")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    res = f"{args.out}/results/phase4/task_b_{run}"
    timings = []

    t = spark.read.parquet(f"{args.out}/model_table").where(F.col("label_b_log").isNotNull())
    num_cols = sorted(c for c in t.columns if c.startswith("f_") and not c.startswith("f_cat_")
                      and c not in {d.strip() for d in args.drop_features.split(",") if d.strip()})
    prep = Pipeline(stages=[
        StringIndexer(inputCol="f_cat_st", outputCol="st_idx", handleInvalid="keep"),
        OneHotEncoder(inputCols=["st_idx"], outputCols=["st_oh"], handleInvalid="keep"),
        VectorAssembler(inputCols=num_cols + ["st_oh"], outputCol="x"),
        StandardScaler(inputCol="x", outputCol="x_scaled", withMean=False, withStd=True),
    ])
    train_raw = t.where(F.col("split") == "train")
    prep_model = prep.fit(train_raw)
    data = prep_model.transform(t).select("pair_id", "year", "split", "label_b_log", "x", "x_scaled").cache()
    train = data.where(F.col("split") == "train")
    if args.train_frac < 1.0:
        train = train.sample(fraction=args.train_frac, seed=42)
    train = train.cache()
    val = data.where(F.col("split") == "val").cache()
    test = data.where(F.col("split") == "test").cache()
    n_train = train.count()
    median_log = train.approxQuantile("label_b_log", [0.5], 0.001)[0]
    print(f"train={n_train:,} val={val.count():,} test={test.count():,} "
          f"median_hours_train={float(__import__('math').expm1(median_log)):.2f}", flush=True)

    rmse_eval = RegressionEvaluator(labelCol="label_b_log", predictionCol="pred", metricName="rmse")
    results, best_overall = [], None
    for split_name, df in (("val", val), ("test", test)):
        results.append(dict(model="baseline", params="training median", split=split_name,
                            train_seconds=0.0, **scores(df.withColumn("pred", F.lit(median_log)))))

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        best = None
        for params in grids(args.quick, args.best)[name]:
            t0 = time.time()
            model = make_model(name, params).setPredictionCol("pred").fit(train)
            secs = round(time.time() - t0, 1)
            score = rmse_eval.evaluate(model.transform(val))
            print(f"[{name}] {params} val RMSE(log)={score:.4f} fit={secs}s", flush=True)
            timings.append((run, name, str(params), n_train, secs))
            if best is None or score < best[0]:
                best = (score, params, model, secs)
        score, params, model, secs = best
        tp_ = model.transform(test).cache()
        for split_name, df in (("val", model.transform(val)), ("test", tp_)):
            results.append(dict(model=name, params=str(params), split=split_name, train_seconds=secs, **scores(df)))
        if best_overall is None or score < best_overall[0]:
            best_overall = (score, name, model, tp_)

    cols = ["model", "params", "split", "rmse_log", "r2_log", "mae_hours", "median_ae_hours", "train_seconds"]
    metrics = spark.createDataFrame([tuple(r[c] for c in cols) for r in results], cols)
    for c in ("rmse_log", "r2_log", "mae_hours", "median_ae_hours"):
        metrics = metrics.withColumn(c, F.round(c, 3))
    print("\n===== Task B results (pick the model on val; report test) =====", flush=True)
    metrics.show(50, truncate=False)
    metrics.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{res}/metrics")

    _, best_name, best_model, best_test = best_overall
    py = best_test.groupBy("year").agg(
        F.count("*").alias("rows"),
        F.round(F.expr("percentile_approx(expm1(label_b_log), 0.5)"), 2).alias("median_actual_h"),
        F.round(F.avg(F.abs(F.expm1("pred") - F.expm1("label_b_log"))), 2).alias("mae_hours"),
    ).orderBy("year")
    print(f"\n===== {best_name}: test error by year =====", flush=True)
    py.show(truncate=False)
    py.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{res}/per_year")

    if hasattr(best_model, "featureImportances"):
        attrs = data.schema["x"].metadata["ml_attr"]["attrs"]
        names = {a["idx"]: a["name"] for kind in attrs.values() for a in kind}
        imp = best_model.featureImportances.toArray()
        top = sorted(((names.get(i, str(i)), float(v)) for i, v in enumerate(imp)), key=lambda z: -z[1])[:20]
        top_df = spark.createDataFrame([(best_name, n, round(v, 4)) for n, v in top], ["model", "feature", "importance"])
        print(f"\n===== {best_name}: top 20 features =====", flush=True)
        top_df.show(20, truncate=False)
        top_df.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{res}/importance")

    spark.createDataFrame(timings, ["run", "model", "params", "train_rows", "fit_seconds"]) \
        .coalesce(1).write.mode("overwrite").option("header", True).csv(f"{res}/timings")
    best_model.write().overwrite().save(f"{args.out}/models/task_b_{run}/{best_name}")
    print(f"\nresults saved to {res}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
