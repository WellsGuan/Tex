import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from algorithms import OptimalAffineUpdate, RegularizedKernelUpdate, ResamplingUpdate, enkf, identity_update
from utilities import ar_1_parameter_initialization, ar_1_prediction, crps_score, data_initialization, parameter_initialization, random_positive_prediction, save_prediction_html, sv_simulation


ROOT = Path(__file__).resolve().parents[1]
CSV_PATH = ROOT / "data" / "DEXUSUK.csv"
PRICE_COLUMN = "DEXUSUK"
ENSEMBLE_SIZES = (1, 5, 10, 30, 64, 128, 512)
N_SAMPLES = 100
K = 5
TRAIN_RATIO = 0.8
EPSILON = 1e-12
SEED = 701
SIMULATION_SEED = 1701
UPDATE_FN = OptimalAffineUpdate
AFFINE_OBSERVATION = "log_squared"
KERNEL_BANDWIDTH = None
KERNEL_GRID_SIZE = 129
KERNEL_TAIL_LOG_DROP = 32.0
PLOT_M = max(ENSEMBLE_SIZES)
PLOT_HORIZON = 1
PLOT_ZOOM = 200
HTML_PATH_LIMIT = 20
USE_FILTER_CACHE = True
SHOW_PLOT = True
RANDOM_POSITIVE_UPPER = None


def _updates(parameter):
    affine = OptimalAffineUpdate(mu_r=parameter[0], observation=AFFINE_OBSERVATION, epsilon=EPSILON)
    resampling = ResamplingUpdate(mu_r=parameter[0], epsilon=EPSILON)
    kernel = RegularizedKernelUpdate(mu_r=parameter[0], q=parameter[3], bandwidth=KERNEL_BANDWIDTH,
                                    grid_size=KERNEL_GRID_SIZE, tail_log_drop=KERNEL_TAIL_LOG_DROP, epsilon=EPSILON)
    if UPDATE_FN is OptimalAffineUpdate:
        selected = affine
    elif UPDATE_FN is ResamplingUpdate:
        selected = resampling
    elif UPDATE_FN is RegularizedKernelUpdate:
        selected = kernel
    else:
        selected = UPDATE_FN
    return {"Selected": selected, "Identity": identity_update, "Resampling": resampling, "Kernel": kernel}


def _plot_methods(result, M):
    score = result["scores"]
    return [
        ("Selected update", result["predictions"][M], score[M], "#0072B2"),
        ("Identity update", result["identity_predictions"][M], score["Identity"][M], "#8A63A8"),
        ("Resampling (k(v))", result["resampling_predictions"][M], score["Resampling"][M], "#B21C3F"),
        ("Logistic kernel", result["kernel_predictions"][M], score["Kernel"][M], "#008B8B"),
        ("AR(1)", result["ar_predictions"], score["AR1"], "#D55E00"),
        ("Positive uniform", result["positive_predictions"], score["RandomPositive"], "#14804A"),
    ]


def _save_scores(result, output_prefix):
    n_train, R = result["n_train"], result["R"]
    groups = [(result["update_name"], result["predictions"], {M: result["scores"][M] for M in result["predictions"]}),
              ("IdentityUpdate", result["identity_predictions"], result["scores"]["Identity"]),
              ("ResamplingUpdate (k(v))", result["resampling_predictions"], result["scores"]["Resampling"]),
              ("RegularizedKernelUpdate (logistic)", result["kernel_predictions"], result["scores"]["Kernel"])]
    path = ROOT / "results" / f"{output_prefix}prediction_scores.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["method", "M", "horizon", "CRPS", "n_origins", "first_origin", "last_origin",
                         "first_target", "last_target", "n_samples", "seed"])
        for name, table, score_table in groups:
            for M, forecast in table.items():
                for step, score in enumerate(score_table[M]):
                    mask = (forecast["targets"][:, step] >= n_train) & (forecast["targets"][:, step] < R.size)
                    origins = forecast["origins"][mask]
                    targets = forecast["targets"][mask, step]
                    writer.writerow([name, M, step+1, score if np.isfinite(score) else "", origins.size,
                                     origins[0] if origins.size else "", origins[-1] if origins.size else "",
                                     targets[0] if targets.size else "", targets[-1] if targets.size else "", N_SAMPLES, SEED])
        for name, forecast in (("AR1", result["ar_predictions"]), ("RandomPositive", result["positive_predictions"])):
            for step, score in enumerate(result["scores"][name]):
                mask = (forecast["targets"][:, step] >= n_train) & (forecast["targets"][:, step] < R.size)
                origins = forecast["origins"][mask]
                targets = forecast["targets"][mask, step]
                writer.writerow([name, "", step+1, score if np.isfinite(score) else "", origins.size,
                                 origins[0] if origins.size else "", origins[-1] if origins.size else "",
                                 targets[0] if targets.size else "", targets[-1] if targets.size else "", N_SAMPLES, SEED])
    print(f"Scores saved to: {path}")


def _save_forecast_plot(result, dataset_name, output_prefix):
    step = PLOT_HORIZON - 1
    reference = result["predictions"][PLOT_M]
    targets = reference["targets"][:, step]
    observed = np.full(targets.size, np.nan)
    known = targets < result["R"].size
    observed[known] = result["R"][targets[known]]
    rows = np.random.default_rng(SEED).integers(N_SAMPLES, size=6)
    windows = [(0, "All rolling forecast origins")]
    if targets.size > PLOT_ZOOM:
        windows.append((targets.size-PLOT_ZOOM, f"Last {PLOT_ZOOM} origins, including unobserved future targets"))
    fig, axes = plt.subplots(len(windows), 1, figsize=(13, 3.2*len(windows)+1.5), squeeze=False)
    methods = _plot_methods(result, PLOT_M)
    for ax, (start, title) in zip(axes[:, 0], windows):
        ax.plot(targets[start:], observed[start:], color="#252525", linewidth=.9, alpha=.8, label="Observed return")
        for row, (name, forecast, _, color) in zip(rows, methods):
            ax.plot(targets[start:], forecast["samples"][row, start:, step], color=color, linewidth=.8, alpha=.7,
                    label=f"{name}, sample {row+1}")
        ax.axvline(result["R"].size-.5, color="#777777", linestyle=":", linewidth=.8)
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Log return")
        ax.grid(alpha=.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].legend(loc="upper left", ncol=2, fontsize=8)
    axes[-1, 0].set_xlabel("Target return index (origin + forecast lead)")
    fig.suptitle(f"{dataset_name} | rolling {K}-step forecasts | displayed lead={PLOT_HORIZON}, M={PLOT_M}", y=.98, fontsize=13)
    notes = [f"{name}: {score[step]:.8g}" for name, _, score, _ in methods]
    text = "Test CRPS at displayed lead (lower is better):\n" + "   |   ".join(notes[:3]) + "\n" + "   |   ".join(notes[3:])
    fig.text(.5, .915, text, ha="center", va="center", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, .86))
    path = ROOT / "png" / f"{output_prefix}enkf_ar1_prediction_comparison.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180)
    if not SHOW_PLOT:
        plt.close(fig)
    print(f"Figure saved to: {path}")
    return fig


def run_experiment(R, *, dataset_name="Real data", output_prefix=""):
    R = np.asarray(R, dtype=float)
    if not 0 < TRAIN_RATIO < 1:
        raise ValueError("TRAIN_RATIO must lie strictly between zero and one")
    if not isinstance(K, (int, np.integer)) or isinstance(K, (bool, np.bool_)) or K < 1:
        raise ValueError("K must be a positive forecast horizon")
    if not 1 <= PLOT_HORIZON <= K:
        raise ValueError("PLOT_HORIZON must lie between 1 and K")
    n_train = int(TRAIN_RATIO * R.size)
    parameter = parameter_initialization(R[:n_train], epsilon=EPSILON)
    S = np.log(np.maximum((R-parameter[0])**2, EPSILON))
    start = n_train-1
    ar_parameter = ar_1_parameter_initialization(R[:n_train])
    ar_predictions = ar_1_prediction(R, N_SAMPLES, *ar_parameter, k=K, seed=SEED, forecast_start=start)
    positive_upper = max(np.sqrt(3*np.mean(R[:n_train]**2)), EPSILON) if RANDOM_POSITIVE_UPPER is None else RANDOM_POSITIVE_UPPER
    positive_predictions = random_positive_prediction(R, N_SAMPLES, positive_upper, k=K, seed=SEED, forecast_start=start)
    scores = {"AR1": crps_score(ar_predictions, R, start=n_train),
              "RandomPositive": crps_score(positive_predictions, R, start=n_train),
              "Identity": {}, "Resampling": {}, "Kernel": {}}
    updates = _updates(parameter)
    update_name = type(updates["Selected"]).__name__
    if isinstance(updates["Selected"], OptimalAffineUpdate):
        update_name += f" ({updates['Selected'].observation})"
        if updates["Selected"].observation == "log_squared_gaussian":
            print("Observation model changed: log-chi-square noise is replaced by matched Gaussian noise.")
    print(f"\n[{dataset_name}] returns={R.size}; training={n_train}; forecast origins={R.size-start}; k={K}; samples={N_SAMPLES}")
    print(f"SV parameter [mu_r, mu_h, phi, q]: {parameter}")
    print(f"AR(1) parameter [c, phi, sigma2]: {ar_parameter}")
    print(f"Test target interval: [{n_train}, {R.size-1}]; scores reported separately for leads 1,...,{K}")
    tables = {name: {} for name in updates}
    for M in dict.fromkeys((1, *ENSEMBLE_SIZES)):
        cache = {}
        for name, update in updates.items():
            if id(update) not in cache:
                if isinstance(update, RegularizedKernelUpdate):
                    print(f"M={M}: evaluating rolling logistic-kernel forecasts...", flush=True)
                cache[id(update)] = enkf(parameter, R, n_samples=N_SAMPLES, k=K, M=M, update_fn=update,
                                         seed=SEED, forecast_start=start,
                                         cache_dir=ROOT/".cache"/"filtering" if USE_FILTER_CACHE else None)
                if cache[id(update)]["filter_cache_hit"]:
                    print(f"M={M}, {name}: reused cached filtering ensembles", flush=True)
            tables[name][M] = cache[id(update)]
            value = crps_score(tables[name][M], R, start=n_train)
            if name == "Selected":
                scores[M] = value
            else:
                scores[name][M] = value
        print(f"M={M}: selected CRPS={np.array2string(scores[M], precision=7)}; "
              f"resampling={np.array2string(scores['Resampling'][M], precision=7)}; "
              f"kernel={np.array2string(scores['Kernel'][M], precision=7)}", flush=True)
    result = {"R": R, "S": S, "n_train": n_train, "parameter": parameter, "update_name": update_name,
              "predictions": tables["Selected"], "identity_predictions": tables["Identity"],
              "resampling_predictions": tables["Resampling"], "kernel_predictions": tables["Kernel"],
              "ar_parameter": ar_parameter, "ar_predictions": ar_predictions,
              "positive_predictions": positive_predictions, "positive_upper": positive_upper, "scores": scores}
    _save_scores(result, output_prefix)
    result["figure"] = _save_forecast_plot(result, dataset_name, output_prefix)
    path = save_prediction_html(
        R, result["predictions"], ar_predictions, scores, ROOT/"results"/f"{output_prefix}enkf_ar1_prediction_viewer.html",
        start=n_train, M=PLOT_M, seed=SEED, update_name=update_name, dataset_name=dataset_name,
        random_predictions=positive_predictions, random_upper=positive_upper, identity_scores=scores["Identity"],
        resampling_predictions=result["resampling_predictions"], resampling_scores=scores["Resampling"],
        kernel_predictions=result["kernel_predictions"], kernel_scores=scores["Kernel"],
        horizon=PLOT_HORIZON, path_limit=HTML_PATH_LIMIT,
    )
    print(f"Interactive viewer saved to: {path}")
    return result


def main():
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if PRICE_COLUMN not in (reader.fieldnames or []):
            raise ValueError(f"CSV does not contain the price column {PRICE_COLUMN}")
        P = np.array([float(row[PRICE_COLUMN]) for row in reader if row[PRICE_COLUMN].strip() not in {"", ".", "NA"}])
    R, _, _ = data_initialization(P, epsilon=EPSILON)
    real = run_experiment(R)
    generation_parameter = real["parameter"].copy()
    simulated_R = sv_simulation(*generation_parameter, size=R.size, seed=SIMULATION_SEED)
    simulation = run_experiment(simulated_R, dataset_name="Simulated SV data", output_prefix="simulated_sv_")
    simulation["generation_parameter"] = generation_parameter
    simulation["simulation_seed"] = SIMULATION_SEED
    with (ROOT/"results"/"simulated_sv_returns.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "R", "S"])
        writer.writerows(zip(range(simulated_R.size), simulated_R, simulation["S"]))
    with (ROOT/"results"/"simulated_sv_parameters.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "mu_r", "mu_h", "phi", "q", "data_seed", "forecast_seed"])
        writer.writerow(["generating", *generation_parameter, SIMULATION_SEED, SEED])
        writer.writerow(["fitted_to_simulated_training_data", *simulation["parameter"], SIMULATION_SEED, SEED])
    size_fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    horizon_fig, horizon_axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, horizon_ax, (name, result) in zip(axes, horizon_axes, (("Real data", real), ("Simulated SV data", simulation))):
        sizes = sorted(result["predictions"])
        for method_index, (label, _, values, color) in enumerate(_plot_methods(result, PLOT_M)):
            if label == "Positive uniform":
                continue
            if method_index < 4:
                key = (None, "Identity", "Resampling", "Kernel")[method_index]
                score = [result["scores"][M][PLOT_HORIZON-1] if key is None else result["scores"][key][M][PLOT_HORIZON-1] for M in sizes]
                ax.plot(sizes, score, marker="o", color=color, label=label)
            else:
                ax.axhline(values[PLOT_HORIZON-1], color=color, linestyle="--", label=label)
            horizon_ax.plot(np.arange(1, K+1), values, marker="o", color=color, label=label)
        ax.set_xscale("log")
        ax.set_xticks(sizes, labels=[str(M) for M in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Ensemble size M")
        ax.set_title(f"{name}, lead={PLOT_HORIZON}")
        horizon_ax.set_xlabel("Forecast lead")
        horizon_ax.set_xticks(np.arange(1, K+1))
        horizon_ax.set_title(f"{name}, M={PLOT_M}")
        for axis in (ax, horizon_ax):
            axis.set_ylabel("Test CRPS (lower is better)")
            axis.grid(alpha=.18)
            axis.legend(fontsize=8)
    for fig, name in ((size_fig, "ensemble_size_crps_comparison.png"), (horizon_fig, "horizon_crps_comparison.png")):
        fig.tight_layout()
        path = ROOT/"png"/name
        fig.savefig(path, dpi=180)
        print(f"Comparison saved to: {path}")
    if SHOW_PLOT:
        plt.show()
    for fig in (real["figure"], simulation["figure"], size_fig, horizon_fig):
        plt.close(fig)
    return {"P": P, "real": real, "simulation": simulation}


if __name__ == "__main__":
    results = main()
