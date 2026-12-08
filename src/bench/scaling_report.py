 """Phase 5: tables and charts from the phase2_all.py timing logs.

Usage: python3 src/bench/scaling_report.py --bucket YOUR_BUCKET
"""

import argparse
import glob
import os
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--bucket", help="Bucket holding results/benchmarks/phase2/, without gs://")
    p.add_argument("--local-dir", help="Folder that already holds the timing CSVs")
    p.add_argument("--full-years", default="2014-2022", help="Year range used for scale-out")
    p.add_argument("--out", default="scaling_report")
    a = p.parse_args()
    if not (a.bucket or a.local_dir):
        p.error("give --bucket or --local-dir")
    return a


def load_runs(folder):
    files = glob.glob(os.path.join(folder, "**", "part-*.csv"), recursive=True)
    if not files:
        raise SystemExit(f"No timing CSVs found under {folder}")
    raw = pd.concat([pd.read_csv(f, dtype={"label": str, "outage_years": str}) for f in files],
                    ignore_index=True)
    raw = raw[raw["run_id"].isin(raw.groupby("label")["run_id"].max())]
    raw["workers"] = raw["label"].str.extract(r"(\d+)w", expand=False).astype(int)

    def step(name, col):
        return raw[raw["step"] == name].set_index("label")[col]

    runs = (raw[["label", "workers", "outage_years"]].drop_duplicates().set_index("label")
            .assign(readings=step("load_outages", "rows"),
                    silver_outages_s=step("silver_outages", "seconds"),
                    total_s=step("TOTAL", "seconds")))
    runs["fixed_steps_s"] = runs["total_s"] - runs["silver_outages_s"]
    return runs.sort_values(["workers", "readings"])


def speedups(runs):
    rows = []
    for years, d in runs.groupby("outage_years"):
        if d["workers"].nunique() < 2:
            continue
        d = d.sort_values("workers")
        base = d.iloc[0]
        for label, r in d.iterrows():
            ratio = r["workers"] / base["workers"]
            row = {"outage_years": years, "label": label, "workers": r["workers"]}
            for col, name in [("silver_outages_s", "silver"), ("total_s", "total")]:
                s = base[col] / r[col]
                row[f"{name}_speedup"] = round(s, 2)
                row[f"{name}_efficiency_pct"] = round(100 * s / ratio)
            rows.append(row)
    return pd.DataFrame(rows)


def chart_scale_up(runs, path):
    up = runs[runs["workers"] == runs["workers"].min()].sort_values("readings")
    m = up["readings"] / 1e6
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(m, up["total_s"] / 60, marker="o", color="C0", label="Whole job")
    ax.plot(m, up["silver_outages_s"] / 60, marker="o", color="C1", label="silver_outages step")
    for x, y, t in zip(m, up["total_s"] / 60, up["outage_years"]):
        ax.annotate(t, (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=9)
    ax.set_xlabel("Outage readings processed (millions)")
    ax.set_ylabel("Run time (minutes)")
    ax.set_title(f"Scale-up: run time vs data size ({int(up['workers'].iloc[0])} workers)")
    ax.set_xlim(0, m.max() * 1.1); ax.set_ylim(0, up["total_s"].max() / 60 * 1.15)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def chart_scale_out(runs, sp, years, path):
    d = runs[runs["outage_years"] == years].sort_values("workers")
    s = sp[sp["outage_years"] == years].sort_values("workers")
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.5))
    a1.plot(d["workers"], d["total_s"] / 60, marker="o", color="C0", label="Whole job")
    a1.plot(d["workers"], d["silver_outages_s"] / 60, marker="o", color="C1", label="silver_outages step")
    a1.set_xlabel("Worker nodes"); a1.set_ylabel("Run time (minutes)")
    a1.set_title(f"Run time vs workers ({years})")
    a1.set_xticks(d["workers"]); a1.set_ylim(bottom=0); a1.grid(alpha=0.3); a1.legend()
    base = s["workers"].min()
    a2.plot(s["workers"], s["workers"] / base, ls="--", color="gray", label="Ideal (linear)")
    a2.plot(s["workers"], s["silver_speedup"], marker="o", color="C1", label="silver_outages step")
    a2.plot(s["workers"], s["total_speedup"], marker="o", color="C0", label="Whole job")
    for _, r in s.iterrows():
        a2.annotate(f"{r['total_efficiency_pct']:.0f}%", (r["workers"], r["total_speedup"]),
                    textcoords="offset points", xytext=(0, -14), ha="center", fontsize=9)
    a2.set_xlabel("Worker nodes"); a2.set_ylabel(f"Speedup vs {int(base)} workers")
    a2.set_title("Speedup (labels: whole-job efficiency)")
    a2.set_xticks(s["workers"]); a2.set_ylim(bottom=0); a2.grid(alpha=0.3); a2.legend()
    fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


def main():
    a = parse_args()
    folder = a.local_dir
    if a.bucket:
        folder = os.path.join(a.out, "timings")
        os.makedirs(folder, exist_ok=True)
        subprocess.run(["gcloud", "storage", "cp", "-r",
                        f"gs://{a.bucket}/results/benchmarks/phase2", folder], check=True)
    os.makedirs(a.out, exist_ok=True)

    runs = load_runs(folder)
    sp = speedups(runs)
    runs.to_csv(os.path.join(a.out, "runs.csv"))
    sp.to_csv(os.path.join(a.out, "speedup.csv"), index=False)
    chart_scale_up(runs, os.path.join(a.out, "scale_up.png"))
    if (sp["outage_years"] == a.full_years).any():
        chart_scale_out(runs, sp, a.full_years, os.path.join(a.out, "scale_out.png"))

    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", None)
    view = runs.assign(total_min=(runs["total_s"] / 60).round(1))
    print(view[["workers", "outage_years", "readings", "silver_outages_s", "total_s", "total_min"]])
    print()
    print(sp.to_string(index=False))
    print(f"\nSaved tables and charts to {a.out}/")


if __name__ == "__main__":
    main()
