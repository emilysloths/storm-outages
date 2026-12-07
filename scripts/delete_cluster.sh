#!/usr/bin/env bash
# Deletes the cluster so it stops using credits. Data in the bucket is not touched.
set -euo pipefail
PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-us-east1}"
CLUSTER="${CLUSTER:-storm-dev}"
gcloud dataproc clusters delete "${CLUSTER}" --project="${PROJECT}" --region="${REGION}" --quiet
