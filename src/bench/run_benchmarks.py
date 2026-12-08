 """Phase 5: scale-up and scale-out runs of phase2_all.py (timings saved by the job itself).

Usage: python3 src/bench/run_benchmarks.py --bucket YOUR_BUCKET
"""

import argparse
import subprocess
import sys

TEAM_BUCKET = "storm-outages"
SCALE_UP = [("2014", "up-2w-2014"), ("2014-2016", "up-2w-2014-16"),
            ("2014-2019", "up-2w-2014-19"), ("2014-2022", "up-2w-2014-22")]
SCALE_OUT = [(4, "out-4w"), (6, "out-6w")]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", required=True, help="Your own bucket name, without gs://")
    p.add_argument("--project", default=None, help="Defaults to the gcloud project")
    p.add_argument("--region", default="us-east1")
    p.add_argument("--cluster", default="bench")
    p.add_argument("--machine", default="n4-standard-2")
    p.add_argument("--keep-cluster", action="store_true", help="Do not delete the cluster at the end")
    p.add_argument("--dry-run", action="store_true", help="Print the commands without running them")
    return p.parse_args()


def main():
    a = parse_args()
    if a.bucket == TEAM_BUCKET:
        sys.exit("Refusing to run against the team bucket: phase2_all.py would overwrite silver/.")

    if a.project is None and not a.dry_run:
        a.project = subprocess.run(["gcloud", "config", "get-value", "project"],
                                   capture_output=True, text=True, check=True).stdout.strip()
    where = [f"--project={a.project or 'PROJECT'}", f"--region={a.region}"]

    def gcloud(*args):
        args = list(args)
        cut = args.index("--") if "--" in args else len(args)
        cmd = ["gcloud", *args[:cut], *where, *args[cut:]]
        print("$ " + " ".join(cmd), flush=True)
        if not a.dry_run:
            subprocess.run(cmd, check=True)

    def run(years, label):
        print(f"\n== {label}: outage years {years}", flush=True)
        gcloud("dataproc", "jobs", "submit", "pyspark", f"gs://{a.bucket}/scripts/phase2_all.py",
               f"--cluster={a.cluster}", "--",
               "--bucket", a.bucket, "--years", years, "--label", label)

    gcloud("dataproc", "clusters", "create", a.cluster,
           "--subnet=default", "--no-address", "--enable-component-gateway",
           "--image-version=2.3-debian12",
           f"--master-machine-type={a.machine}", "--master-boot-disk-type=hyperdisk-balanced",
           "--master-boot-disk-size=50",
           "--num-workers=2", f"--worker-machine-type={a.machine}",
           "--worker-boot-disk-type=hyperdisk-balanced", "--worker-boot-disk-size=50",
           "--scopes=https://www.googleapis.com/auth/cloud-platform",
           "--properties=spark:spark.dataproc.engine=default",
           "--max-idle=30m", "--max-age=4h")
    try:
        for years, label in SCALE_UP:
            run(years, label)
        for workers, label in SCALE_OUT:
            gcloud("dataproc", "clusters", "update", a.cluster, f"--num-workers={workers}")
            run("2014-2022", label)
    finally:
        if not a.keep_cluster:
            gcloud("dataproc", "clusters", "delete", a.cluster, "--quiet")

    print(f"\nDone. Timings: gs://{a.bucket}/results/benchmarks/phase2/")
    print(f"Next: python3 src/bench/scaling_report.py --bucket {a.bucket}")


if __name__ == "__main__":
    main()
