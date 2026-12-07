# storm-outages

Big Data Technologies project: estimating whether a storm causes a large power outage in a US county, and how long restoration takes, from EAGLE-I outage readings (2014–2022, ~165M rows) and NOAA Storm Events, with PySpark on Google Cloud Dataproc.

## Where things live

| What | Where |
| --- | --- |
| Raw, bronze and silver data (Phases 1–2, built by a teammate) | `gs://storm-outages/raw/`, `bronze/`, `silver/` |
| This run's gold layer (Phase 3 onward) | `gs://storm-outages/gold_sakshi/` |
| Code | this repo |

Never write into `raw/`, `bronze/` or `silver/`.

## Repo layout

```
scripts/            create_cluster.sh, submit.sh, delete_cluster.sh
src/gold/           build_outage_events.py (Phase 3a), pair_storms.py (Phase 3b)
tests/              make_fake_silver.py: tiny fake silver layer for a local smoke test
notebooks/          exploration and charts for the deck
```

## Phase 3: outage events and storm pairing

```
./scripts/create_cluster.sh                                   # about 2 minutes
./scripts/submit.sh src/gold/build_outage_events.py --years 2014
./scripts/submit.sh src/gold/pair_storms.py --years 2014
# check the printed counts, then run all years:
./scripts/submit.sh src/gold/build_outage_events.py --years 2014-2022
./scripts/submit.sh src/gold/pair_storms.py --years 2014-2022
./scripts/delete_cluster.sh
```

Outputs:

| Path | One row per |
| --- | --- |
| `gold_sakshi/outage_events/` | outage event (county, start, end, peak, restoration time) |
| `gold_sakshi/storm_outage_pairs/` | storm episode × county, with labels `large_outage_2/5/10` and `restoration_label_hours` |
| `gold_sakshi/results/phase3_counts/` | row counts at each step |
| `gold_sakshi/results/benchmarks/phase3/` | step timings, for the scaling slides |

Default rules (each can be changed with a flag; see the top of each script): active reading = at least 1% of customers out; a gap over 60 minutes starts a new event; restoration = back to 10% of the peak, or the data stops; storm episodes capped at 48 hours; an outage pairs with a storm if it starts from 1 hour before to 6 hours after it.

## Local smoke test

```
pip install -r requirements.txt
python tests/make_fake_silver.py /tmp/fake/silver
python src/gold/build_outage_events.py --silver /tmp/fake/silver --out /tmp/fake/gold --years 2014
python src/gold/pair_storms.py --silver /tmp/fake/silver --out /tmp/fake/gold --years 2014
```

Expected: 4 outage events and 4 storm–county pairs, 1 of them a large outage.
