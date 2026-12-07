"""Phase 4b: Task A - will this storm cause a large outage (>= 5 % out) in this county?

Reads  : <out>/model_table                 (from build_features.py)
Writes : <out>/results/phase4/task_a_<run>/{metrics,per_year,importance,timings}/
         <out>/models/task_a_<run>/<best model>/

Models : baseline (always predict the base rate), Logistic Regression,
         Random Forest, Gradient-Boosted Trees (Spark MLlib).
Imbalance: class weights, so positives and negatives count equally in training.
Tuning : a small grid per model, picked by PR-AUC on the validation split.
Threshold: the one with the best F1 on validation, then applied to test.
Test is used once, at the end, for every model.
"""

import argparse
import time
from datetime import datetime, timezone

from pyspark.ml import Pipeline
from pyspark.ml.classification import GBTClassifier, LogisticRegression, RandomForestClassifier
from pyspark.ml.evaluation import BinaryClassificationEvaluator
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.ml.functions import vector_to_array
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
            "gbt": [dict(maxIter=100, maxDepth=6, stepSize=0.1)],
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
        return LogisticRegression(featuresCol="x_scaled", labelCol="label_a", weightCol="w", maxIter=100, **params)
    if name == "rf":
        return RandomForestClassifier(featuresCol="x", labelCol="label_a", weightCol="w", seed=42,
                                      subsamplingRate=0.8, **params)
    return GBTClassifier(featuresCol="x", labelCol="label_a", weightCol="w", seed=42, **params)


def best_f1_threshold(df):
    """Scan thresholds on validation predictions (small: collected to the driver)."""
    rows = sorted(((r["p"], r["label_a"]) for r in df.select("p", "label_a").collect()), reverse=True)
    total_pos = sum(y for _, y in rows)
    best, tp, fp = (0.0, 0.5), 0, 0
    for i, (p, y) in enumerate(rows):
        tp += y
        fp += 1 - y
        if i + 1 < len(rows) and rows[i + 1][0] == p:
            continue
        prec = tp / (tp + fp)
        rec = tp / total_pos if total_pos else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        if f1 > best[0]:
            best = (f1, p)
    return best[1]


def scores(df, thr):
    pr = BinaryClassificationEvaluator(labelCol="label_a", rawPredictionCol="p", metricName="areaUnderPR")
    roc = BinaryClassificationEvaluator(labelCol="label_a", rawPredictionCol="p", metricName="areaUnderROC")
    c = df.agg(
        F.sum(((F.col("p") >= thr) & (F.col("label_a") == 1)).cast("int")).alias("tp"),
        F.sum(((F.col("p") >= thr) & (F.col("label_a") == 0)).cast("int")).alias("fp"),
        F.sum(((F.col("p") < thr) & (F.col("label_a") == 1)).cast("int")).alias("fn"),
    ).first()
    tp, fp, fn = c["tp"] or 0, c["fp"] or 0, c["fn"] or 0
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return dict(pr_auc=pr.evaluate(df), roc_auc=roc.evaluate(df), precision=prec, recall=rec, f1=f1)


def main():
    args = parse_args()
    run = args.run_label or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    spark = (
        SparkSession.builder.appName("phase4_train_task_a")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.sql.defaultCatalog", "spark_catalog")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("WARN")
    res = f"{args.out}/results/phase4/task_a_{run}"
    timings = []

    t = spark.read.parquet(f"{args.out}/model_table").where(F.col("label_a").isNotNull())
    num_cols = sorted(c for c in t.columns if c.startswith("f_") and not c.startswith("f_cat_")
                      and c not in {d.strip() for d in args.drop_features.split(",") if d.strip()})

    # Shared preparation, fitted on train only
    prep = Pipeline(stages=[
        StringIndexer(inputCol="f_cat_st", outputCol="st_idx", handleInvalid="keep"),
        OneHotEncoder(inputCols=["st_idx"], outputCols=["st_oh"], handleInvalid="keep"),
        VectorAssembler(inputCols=num_cols + ["st_oh"], outputCol="x"),
        StandardScaler(inputCol="x", outputCol="x_scaled", withMean=False, withStd=True),
    ])
    train_raw = t.where(F.col("split") == "train")
    prep_model = prep.fit(train_raw)
    pos_rate = train_raw.agg(F.avg("label_a")).first()[0]
    w = F.when(F.col("label_a") == 1, 0.5 / pos_rate).otherwise(0.5 / (1 - pos_rate))

    data = prep_model.transform(t).withColumn("w", w).select(
        "pair_id", "year", "split", "label_a", "w", "x", "x_scaled"
    ).cache()
    train = data.where(F.col("split") == "train")
    if args.train_frac < 1.0:
        train = train.sample(fraction=args.train_frac, seed=42)
    train = train.cache()
    val = data.where(F.col("split") == "val").cache()
    test = data.where(F.col("split") == "test").cache()
    n_train = train.count()
    print(f"train={n_train:,} val={val.count():,} test={test.count():,} "
          f"positive_rate_train={pos_rate:.4f} features={len(num_cols)} numeric + state one-hot", flush=True)

    pr_eval = BinaryClassificationEvaluator(labelCol="label_a", rawPredictionCol="p", metricName="areaUnderPR")
    prob1 = vector_to_array("probability")[1]

    results, best_overall = [], None

    # Baseline: every row gets the training base rate (PR-AUC = share of positives)
    for split_name, df in (("val", val), ("test", test)):
        pr_base = df.agg(F.avg("label_a")).first()[0]
        results.append(dict(model="baseline", params="base rate", split=split_name,
                            pr_auc=pr_base, roc_auc=0.5, precision=pr_base, recall=1.0,
                            f1=2 * pr_base / (pr_base + 1), threshold=0.0, train_seconds=0.0))

    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        best = None
        for params in grids(args.quick, args.best)[name]:
            t0 = time.time()
            model = make_model(name, params).fit(train)
            secs = round(time.time() - t0, 1)
            vp = model.transform(val).withColumn("p", prob1)
            score = pr_eval.evaluate(vp)
            print(f"[{name}] {params} val PR-AUC={score:.4f} fit={secs}s", flush=True)
            timings.append((run, name, str(params), n_train, secs))
            if best is None or score > best[0]:
                best = (score, params, model, secs)
        score, params, model, secs = best
        vp = model.transform(val).withColumn("p", prob1).cache()
        thr = best_f1_threshold(vp)
        tp_ = model.transform(test).withColumn("p", prob1).cache()
        for split_name, df in (("val", vp), ("test", tp_)):
            s = scores(df, thr)
            results.append(dict(model=name, params=str(params), split=split_name, threshold=thr,
                                train_seconds=secs, **s))
        test_score = results[-1]["pr_auc"]
        if best_overall is None or score > best_overall[0]:
            best_overall = (score, name, model, tp_)
        print(f"[{name}] best {params}: test PR-AUC={test_score:.4f} threshold={thr:.3f}", flush=True)

    # ---- Outputs ----------------------------------------------------------
    cols = ["model", "params", "split", "pr_auc", "roc_auc", "precision", "recall", "f1", "threshold", "train_seconds"]
    metrics = spark.createDataFrame([tuple(r[c] for c in cols) for r in results], cols)
    for c in ("pr_auc", "roc_auc", "precision", "recall", "f1", "threshold"):
        metrics = metrics.withColumn(c, F.round(c, 4))
    print("\n===== Task A results (pick the model on val; report test) =====", flush=True)
    metrics.show(50, truncate=False)
    metrics.coalesce(1).write.mode("overwrite").option("header", True).csv(f"{res}/metrics")

    _, best_name, best_model, best_test = best_overall
    years = [r["year"] for r in best_test.select("year").distinct().orderBy("year").collect()]
    per_year = []
    for y in years:
        d = best_test.where(F.col("year") == y)
        n, pos = d.count(), d.agg(F.sum("label_a")).first()[0] or 0
        pra = pr_eval.evaluate(d) if 0 < pos < n else None
        per_year.append((best_name, int(y), n, int(pos), round(pos / n, 4) if n else None,
                         round(pra, 4) if pra is not None else None))
    py = spark.createDataFrame(per_year, "model string, year int, rows long, positives long, "
                                         "base_rate double, pr_auc double")
    print(f"\n===== {best_name}: test PR-AUC by year (compare with base_rate) =====", flush=True)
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
    best_model.write().overwrite().save(f"{args.out}/models/task_a_{run}/{best_name}")
    print(f"\nresults saved to {res}", flush=True)
    spark.stop()


if __name__ == "__main__":
    main()
