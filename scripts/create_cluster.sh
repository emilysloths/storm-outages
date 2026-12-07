#!/usr/bin/env bash
# Creates a small Dataproc cluster that fits the free trial's 8-vCPU limit.
# Usage: ./scripts/create_cluster.sh            (1 master + 2 workers = 6 vCPUs)
#        NUM_WORKERS=3 ./scripts/create_cluster.sh   (8 vCPUs, the free-trial maximum)
# Settings follow the teammate's Phase 1-2 handoff, minus her staging bucket,
# so job files stay in your own project.
set -euo pipefail

PROJECT="${PROJECT:-$(gcloud config get-value project 2>/dev/null)}"
REGION="${REGION:-us-east1}"
CLUSTER="${CLUSTER:-storm-dev}"
NUM_WORKERS="${NUM_WORKERS:-2}"
MACHINE="${MACHINE:-n4-standard-2}"

echo "Creating ${CLUSTER} in ${PROJECT} (${REGION}): 1 master + ${NUM_WORKERS} workers, ${MACHINE}"

gcloud dataproc clusters create "${CLUSTER}" \
  --project="${PROJECT}" --region="${REGION}" \
  --subnet=default --no-address --enable-component-gateway \
  --image-version=2.3-debian12 \
  --master-machine-type="${MACHINE}" --master-boot-disk-type=hyperdisk-balanced --master-boot-disk-size=50 \
  --num-workers="${NUM_WORKERS}" --worker-machine-type="${MACHINE}" \
  --worker-boot-disk-type=hyperdisk-balanced --worker-boot-disk-size=50 \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --properties=spark:spark.dataproc.engine=default \
  --max-idle=30m --max-age=4h
