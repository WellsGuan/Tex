import base64
import csv
import hashlib
import json
from pathlib import Path
import random
import re
import statistics

import numpy as np

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
DATA = ROOT / "data"
SEEDS = (701, 702, 703, 704, 705)
SIZES = (1, 5, 10, 30, 64, 128, 512)
METHODS = {"affine": "OptimalAffineUpdate (log_squared)", "resampling": "ResamplingUpdate (k(v))",
           "kernel": "RegularizedKernelUpdate (logistic)", "ar1": "AR1"}


def read_csv(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save_csv(name, rows):
    with (DATA / name).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def pool(rows, method, M):
    selected = [r for r in rows if r["method"] == method and r["M"] == M]
    assert len(selected) == 5 and all(r.get("status", "success") == "success" for r in selected)
    counts = [int(r["n_origins"]) for r in selected]
    assert sum(counts) == 14005
    return sum(float(r["CRPS"]) * n for r, n in zip(selected, counts)) / sum(counts)


def table(dataset, values, repeated):
    lines = [r"\begin{tabular}{rrrr}", r"\toprule", r"$N_e$ & Affine & Resampling & Kernel\\", r"\midrule"]
    for M in SIZES:
        cells = [values[(method, M)] for method in ("affine", "resampling", "kernel")]
        if repeated:
            entries = [f"{statistics.mean(x):.5f} ({statistics.variance(x)*1e6:.2f})" for x in cells]
        else:
            entries = [r"\textbf{"+f"{x:.5f}"+"}" if abs(x-min(cells))<1e-12 else f"{x:.5f}" for x in cells]
        lines.append(str(M)+" & "+" & ".join(entries)+r"\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    name = f"table_{'repeated' if repeated else 'seed701'}_{dataset}.tex"
    (DATA / name).write_text("\n".join(lines)+"\n")


def main():
    DATA.mkdir(exist_ok=True)
    metadata = {"seeds": list(SEEDS), "ensemble_sizes": list(SIZES), "n_samples": 100,
                "horizons": [1,2,3,4,5], "normalization": "Each seed uses its own random-positive reference.",
                "variance_units": "Repeated-run table values in parentheses equal sample variance times 1e6.",
                "sd_convention": "Sample standard deviation across five fixed-data runs (ddof=1).", "datasets": {}}
    differences = {M: {"Ne": M} for M in SIZES}
    single_export, repeated_export = [], []
    rng = random.Random(20261202)
    summary = read_csv(PROJECT / "results/seed_repeats/score_summary.csv")
    source_paths = []
    for dataset, prefix, origin in (("real", "", 11565), ("simulation", "simulated_sv_", 12636)):
        runs, per_lead = {}, {}
        for seed in SEEDS:
            path = PROJECT / "results" / f"{prefix}prediction_scores.csv" if seed == 701 else PROJECT / "results/seed_repeats" / f"{dataset}_seed_{seed}.csv"
            source_paths.append(path)
            rows = read_csv(path)
            assert len(rows) == 115 and all(int(r["seed"]) == seed for r in rows)
            reference = pool(rows, "RandomPositive", "")
            lead_reference = {int(r["horizon"]): float(r["CRPS"]) for r in rows if r["method"] == "RandomPositive"}
            for method, label in METHODS.items():
                for M in ((0,) if method == "ar1" else SIZES):
                    runs[(method, M, seed)] = pool(rows, label, "" if M == 0 else str(M)) / reference
                selected = [r for r in rows if r["method"] == label and r["M"] == ("" if method == "ar1" else "512")]
                per_lead[(method, seed)] = [float(r["CRPS"]) / lead_reference[int(r["horizon"])] for r in sorted(selected, key=lambda r:int(r["horizon"]))]
        single = {(method, M): runs[(method, M, 701)] for method in METHODS for M in ((0,) if method == "ar1" else SIZES)}
        repeated = {(method, M): [runs[(method, M, seed)] for seed in SEEDS] for method, M in single}
        table(dataset, single, False)
        table(dataset, repeated, True)
        sizes = []
        for M in SIZES:
            row = {"Ne": M}
            for method in METHODS:
                values = repeated[(method, 0 if method == "ar1" else M)]
                row[method] = statistics.mean(values)
                row[method+"_sd"] = statistics.stdev(values)
                source_method = {"affine":"Affine","resampling":"Resampling","kernel":"Kernel","ar1":"AR(1)"}[method]
                existing = next(r for r in summary if r["dataset"]==dataset and r["method"]==source_method and r["M"]==("" if method=="ar1" else str(M)))
                assert abs(float(existing["relative_CRPS_mean"])-row[method]) < 1e-12
                assert abs(float(existing["relative_CRPS_sd"])-row[method+"_sd"]) < 1e-12
                single_export.append({"dataset":dataset,"Ne":M,"method":method,"score":single[(method,0 if method=="ar1" else M)]})
                repeated_export.append({"dataset":dataset,"Ne":M,"method":method,"mean":row[method],"variance":statistics.variance(values)})
            sizes.append(row)
            delta = [runs[("kernel",M,seed)]-runs[("resampling",M,seed)] for seed in SEEDS]
            differences[M][dataset] = statistics.mean(delta)
            differences[M][dataset+"_sd"] = statistics.stdev(delta)
        save_csv(f"ensemble_{dataset}.csv", sizes)
        horizons = []
        for lead in range(1,6):
            row = {"lead":lead}
            for method in METHODS:
                values = [per_lead[(method,seed)][lead-1] for seed in SEEDS]
                row[method] = statistics.mean(values)
                row[method+"_sd"] = statistics.stdev(values)
            horizons.append(row)
        save_csv(f"horizon_{dataset}.csv", horizons)
        html_path = PROJECT / "results" / f"{prefix}enkf_ar1_prediction_viewer.html"
        source_paths.append(html_path)
        payload = json.loads(re.search(r'<script type="application/json" id="forecast-data">(.*?)</script>', html_path.read_text(), re.S)[1])
        assert payload["horizon_count"] == 5 and payload["sample_count"] == 100
        sample = rng.randrange(payload["display_count"])
        j = payload["origins"].index(origin)
        paths = []
        decoded = {}
        for method, key in (("affine","enkf"),("resampling","resampling"),("kernel","kernel"),("ar1","ar1")):
            encoded = payload[key] if key == "ar1" else payload[key]["512"]
            decoded[method] = np.frombuffer(base64.b64decode(encoded),dtype="<f4").reshape(payload["display_count"],5,payload["length"])
        for lead in range(1,6):
            row = {"lead":lead,"observed":payload["observed"][origin+lead]}
            row.update({method:float(values[sample,lead-1,j]) for method,values in decoded.items()})
            paths.append(row)
        save_csv(f"paths_{dataset}.csv", paths)
        origin_date = None
        if dataset == "real":
            prices = [r for r in read_csv(PROJECT/"data/DEXUSUK.csv") if r["DEXUSUK"] not in {"",".","NA"}]
            origin_date = prices[origin+1]["observation_date"]
        metadata["datasets"][dataset] = {"origin_one_based":origin+1,"origin_date":origin_date,"path_one_based":sample+1,
            "displayed_paths_available":payload["display_count"],"path_precision":"float32 values exported by the existing viewer",
            "ar1_seed701":single[("ar1",0)],"ar1_mean":statistics.mean(repeated[("ar1",0)]),
            "ar1_variance":statistics.variance(repeated[("ar1",0)])}
    save_csv("kernel_difference.csv", list(differences.values()))
    save_csv("single_seed_scores.csv", single_export)
    save_csv("repeated_scores.csv", repeated_export)
    metadata["sources"] = {str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths}
    (DATA/"metadata.json").write_text(json.dumps(metadata,indent=2)+"\n")
    print("Prepared native chart data and checked all pooled scores against the report.")
    for name, values in metadata["datasets"].items():print(name, values)


if __name__ == "__main__":
    main()
