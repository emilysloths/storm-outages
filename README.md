# storm-outages

Big Data Technologies project: estimating whether a storm causes a large power outage in a US county (Task A), and how long restoration takes (Task B), from EAGLE-I outage readings (2014–2022, about 165M rows) and NOAA Storm Events, with PySpark and Spark MLlib on Google Cloud Dataproc.

## Where things live

| What | Where |
| --- | --- |
| Raw, bronze and silver data (Phases 1–2, built by a teammate) | `gs://storm-outages/raw/`, `bronze/`, `silver/` |
| This run's gold layer, models and results (Phases 3–5) | `gs://storm-outages/gold_sakshi/` |
| Code | this repo |

Never write into `raw/`, `bronze/` or `silver/`.

## Pipeline at a glance

| Phase | Script | Reads | Writes | Presentation section |
| --- | --- | --- | --- | --- |
| 3a | `src/gold/build_outage_events.py` | `silver/outages` | `outage_events/` | Data pre-processing / ETL |
| 3b | `src/gold/pair_storms.py` | `silver/storms`, `silver/county_quality`, `outage_events/` | `storm_outage_pairs/` (labels) | Data pre-processing / ETL |
| 3 checks | `src/gold/check_gold.py`, `check_years.py`, `check_counties.py`, `check_sample.py` | gold and silver | `results/phase3_checks/` | Data (quality issues found) |
| 4a | `src/features/build_features.py` | `storm_outage_pairs/`, `outage_events/` | `model_table/` (features, labels, split) | Solution |
| 4b | `src/models/train_task_a.py` | `model_table/` | `results/phase4/task_a_<run>/`, `models/task_a_<run>/` | Solution, Metrics |
| 4c | `src/models/train_task_b.py` | `model_table/` | `results/phase4/task_b_<run>/`, `models/task_b_<run>/` | Solution, Metrics |
| 5 | the scripts above with `--train-frac`, `NUM_WORKERS`, `--run-label` | — | timings in each results folder | Scaling up and scaling out |

## Repo layout

```
scripts/            create_cluster.sh, submit.sh, delete_cluster.sh
src/gold/           Phase 3: build_outage_events.py, pair_storms.py, check_*.py diagnostics
src/features/       Phase 4: build_features.py (model table + grouped random split)
src/models/         Phase 4: train_task_a.py (classification), train_task_b.py (regression)
tests/              make_fake_silver.py: tiny fake silver layer for a local smoke test
notebooks/          exploration and charts for the deck
```

## Phase 3: outage events and storm pairing

```
./scripts/create_cluster.sh                                   # about 2 minutes
./scripts/submit.sh src/gold/build_outage_events.py --years 2014-2022
./scripts/submit.sh src/gold/pair_storms.py --years 2014-2022
./scripts/submit.sh src/gold/check_gold.py                    # per-year counts and sanity checks
```

Rules (each can be changed with a flag; see the top of each script): active reading = at least 1% of customers out; a gap over 60 minutes starts a new event; restoration = back to 10% of the peak, or the data stops (`restored_by_gap`); storm episodes capped at 48 hours; an outage pairs with a storm if it starts from 1 hour before to 6 hours after it; storms before a state's outage data begins are dropped.

**Silver-layer bug handled here:** in `silver/outages`, `pct_out_capped` is 1.0 when `customers_out` is null (6,763,505 readings, all in 2017–2021). `build_outage_events.py` drops those readings and recomputes percent out itself. Found with the `check_*.py` scripts.

Results (2014–2022): 165,032,017 readings read; 6,763,505 dropped; 584,036 outage events; 235,073 storm–county pairs; 229,553 with a reliable customer count; 24,915 large outages (≥ 5% out, 10.9%).

## Phase 4: features and models

```
./scripts/submit.sh src/features/build_features.py
./scripts/submit.sh src/models/train_task_a.py      # full grid: LR, RF, GBT
./scripts/submit.sh src/models/train_task_b.py
```

- Features: 46 storm, timing and county-size features known when the storm starts, plus state. No damage or outage columns.
- Split: random 70/15/15 (seed 42), grouped by NOAA storm episode (episodes that share an outage are merged), stratified on large outage.
- Task A uses class weights and picks each model's setting on validation PR-AUC; Task B predicts log(1 + hours) on outages with an observed recovery.
- Useful flags: `--quick` (one setting per model), `--best` (only the winning setting), `--models gbt`, `--drop-features a,b`, `--train-frac 0.5`, `--run-label name`.

Final models (GBT, without NOAA episode length; run label `no_episode`):

| Task | Test metric | Model | Baseline |
| --- | --- | --- | --- |
| A: large outage (≥ 5% out) | PR-AUC | 0.370 | 0.110 |
| A | ROC-AUC / precision / recall / F1 | 0.80 / 0.34 / 0.51 / 0.41 | 0.50 / 0.11 / 1.00 / 0.20 |
| B: restoration hours | MAE (hours) | 7.80 | 8.35 |
| B | R² on log hours | 0.195 | −0.02 |

## Phase 5: scaling

```
# scale-up: share of training rows on 2 workers
./scripts/submit.sh src/models/train_task_a.py --best --models gbt --drop-features f_episode_hours,f_long_episode --train-frac 0.25 --run-label scale_w2_f25
# scale-out: 3 workers (8 vCPUs, the free-trial maximum)
NUM_WORKERS=3 ./scripts/create_cluster.sh
OUT=gs://storm-outages/gold_sakshi/bench ./scripts/submit.sh src/gold/build_outage_events.py --years 2014-2022 --run-label scale_w3
```

| Job | 2 workers | 3 workers | Speedup |
| --- | --- | --- | --- |
| Build outage events (165M readings), main step | 415.6 s | 306.1 s | 1.36× |
| Pair storms (235k pairs), main step | 78.9 s | 67.4 s | 1.17× |
| Task A GBT training (160k rows) | 116.0 s | 115.3 s | 1.01× |
| Task B GBT training (34k rows) | 58.9 s | 50.8 s | 1.16× |

Scale-up on 2 workers:

| Years | Readings | Build events (main step) | Pairs | Pair storms (main step) |
| --- | --- | --- | --- | --- |
| 2014 | 1.7M | 26.9 s | 3,144 | 55.9 s |
| 2014–2016 | 27.9M | 113.8 s | 57,696 | 60.9 s |
| 2014–2019 | 88.9M | 273.4 s | 147,828 | 67.9 s |
| 2014–2022 | 165.0M | 415.6 s | 235,073 | 78.9 s |

Task A training took 89.6 s / 100.4 s / 116.0 s on 25% / 50% / 100% of the rows, with test PR-AUC 0.340 / 0.360 / 0.370. Benchmark runs write to `gold_sakshi/bench/` (labels `scale_w2_y14`, `scale_w2_y16`, `scale_w2_y19`, `scale_w3`). Each setup ran once.

Always finish with `./scripts/delete_cluster.sh`.

## Local smoke test

```
pip install -r requirements.txt
python tests/make_fake_silver.py /tmp/fake/silver
python src/gold/build_outage_events.py --silver /tmp/fake/silver --out /tmp/fake/gold --years 2014
python src/gold/pair_storms.py --silver /tmp/fake/silver --out /tmp/fake/gold --years 2014
```

Expected: 4 outage events and 4 storm–county pairs, 1 of them a large outage. The model scripts need more rows than the fake layer has; they were tested on a synthetic table of about 6,000 pairs.

## Phase 1: ingest and bronze (Neha)

- `scripts/ingest_raw_v2.sh`, `scripts/ingest_remaining.sh`: download EAGLE-I (Figshare 24237376) and NOAA Storm Events details 2014–2022 into `gs://storm-outages/raw/` (resumable).
- `scripts/bronze.py`: raw CSV → typed Parquet partitioned by year in `gs://storm-outages/bronze/`, plus row counts per year.
- `notebooks/Phase1_Bronze_on_Dataproc.ipynb`: submits `bronze.py` to Dataproc from Colab and previews the output.
- Result: 165,032,017 EAGLE-I rows vs 165,032,026 in the paper (−9); 553,569 NOAA events. See `results/phase1_row_counts.csv`.

Figshare blocked downloads from Cloud Shell (HTTP 403) partway through, so the 2021 and 2022 outage files were downloaded in a browser and uploaded through the Console.

## Data sources

- EAGLE-I: https://figshare.com/articles/dataset/The_Environment_for_Analysis_of_Geo-Located_Energy_Information_s_Recorded_Electricity_Outages_2014-2022/24237376
- NOAA Storm Events: https://www.ncei.noaa.gov/pub/data/swdi/stormevents/csvfiles/
- NWS zone–county correlation: https://www.weather.gov/gis/ZoneCounty

Data is not stored in this repo.
