#!/usr/bin/env bash
# Runs one PySpark script from this repo on the Dataproc cluster.
# Usage: ./scripts/submit.sh src/gold/build_outage_events.py --years 2014
# --silver and --out are added for you (override with SILVER=... OUT=...).
set -euo pipefail

JOB="$1"; shift
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-us-east1}"
CLUSTER="${CLUSTER:-storm-dev}"
SILVER="${SILVER:-gs://storm-outages/silver}"
OUT="${OUT:-gs://storm-outages/gold_sakshi}"

gcloud dataproc jobs submit pyspark "${JOB}" \
  --project="${PROJECT}" --region="${REGION}" --cluster="${CLUSTER}" \
  -- --silver "${SILVER}" --out "${OUT}" "$@"
