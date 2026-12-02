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
K = 100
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
PLOT_ZOOM = 200
SHOW_PLOT = True
RANDOM_POSITIVE_UPPER = None


def run_experiment(R, *, dataset_name="Real data", output_prefix=""):
    R = np.asarray(R, dtype=float)
    if not 0 < TRAIN_RATIO < 1:
        raise ValueError("TRAIN_RATIO must lie strictly between zero and one")
    n_train = int(TRAIN_RATIO * R.size)
    parameter = parameter_initialization(R[:n_train], epsilon=EPSILON)
    if UPDATE_FN is OptimalAffineUpdate:
        update_fn = OptimalAffineUpdate(mu_r=parameter[0], observation=AFFINE_OBSERVATION, epsilon=EPSILON)
    elif UPDATE_FN is ResamplingUpdate:
        update_fn = ResamplingUpdate(mu_r=parameter[0], epsilon=EPSILON)
    elif UPDATE_FN is RegularizedKernelUpdate:
        update_fn = RegularizedKernelUpdate(mu_r=parameter[0], q=parameter[3], bandwidth=KERNEL_BANDWIDTH,
                                            grid_size=KERNEL_GRID_SIZE, tail_log_drop=KERNEL_TAIL_LOG_DROP, epsilon=EPSILON)
    else:
        update_fn = UPDATE_FN
    resampling_fn = update_fn if UPDATE_FN is ResamplingUpdate else ResamplingUpdate(mu_r=parameter[0], epsilon=EPSILON)
    kernel_fn = update_fn if UPDATE_FN is RegularizedKernelUpdate else RegularizedKernelUpdate(
        mu_r=parameter[0], q=parameter[3], bandwidth=KERNEL_BANDWIDTH, grid_size=KERNEL_GRID_SIZE,
        tail_log_drop=KERNEL_TAIL_LOG_DROP, epsilon=EPSILON,
    )
    update_name = type(update_fn).__name__
    if isinstance(update_fn, OptimalAffineUpdate):
        update_name += f" ({update_fn.observation})"
    S = np.log(np.maximum((R - parameter[0])**2, EPSILON))
    ar_parameter = ar_1_parameter_initialization(R[:n_train])
    ar_predictions = ar_1_prediction(R, K, *ar_parameter, seed=SEED)
    scores = {"AR1": crps_score(ar_predictions, R, start=n_train)}
    positive_upper = max(np.sqrt(3 * np.mean(R[:n_train]**2)), EPSILON) if RANDOM_POSITIVE_UPPER is None else RANDOM_POSITIVE_UPPER
    positive_predictions = random_positive_prediction(R, K, positive_upper, seed=SEED)
    scores["RandomPositive"] = crps_score(positive_predictions, R, start=n_train)

    print(f"\n[{dataset_name}] Returns: {R.size}; training returns: {n_train}")
    print(f"parameter [mu_r, mu_h, phi, q]: {parameter}")
    print(f"AR(1) parameter [c, phi, sigma2]: {ar_parameter}")
    print(f"Test interval: [{n_train}, {R.size - 1}]; observations: {R.size - n_train}")
    print(f"AR(1) CRPS: {scores['AR1']:.8g}")
    print(f"Random positive Uniform(0, {positive_upper:.8g}) CRPS: {scores['RandomPositive']:.8g}")
    print(f"EnKF update: {update_name}")
    print(f"Logistic kernel: bandwidth={KERNEL_BANDWIDTH or 'manuscript q/M scale'}; "
          f"grid size={KERNEL_GRID_SIZE}; tail log drop={KERNEL_TAIL_LOG_DROP}")
    if isinstance(update_fn, OptimalAffineUpdate) and update_fn.observation == "log_squared_gaussian":
        print("Observation model changed: log-chi-square noise is replaced by matched Gaussian noise.")

    predictions = {}
    identity_predictions = {}
    resampling_predictions = {}
    kernel_predictions = {}
    scores["Identity"] = {}
    scores["Resampling"] = {}
    scores["Kernel"] = {}
    for M in dict.fromkeys((1, *ENSEMBLE_SIZES)):
        identity_predictions[M] = enkf(parameter, R, K, M=M, update_fn=identity_update, seed=SEED)
        scores["Identity"][M] = crps_score(identity_predictions[M], R, start=n_train)
        predictions[M] = enkf(parameter, R, K, M=M, update_fn=update_fn, seed=SEED)
        scores[M] = crps_score(predictions[M], R, start=n_train)
        resampling_predictions[M] = (
            predictions[M] if update_fn is resampling_fn else
            enkf(parameter, R, K, M=M, update_fn=resampling_fn, seed=SEED)
        )
        scores["Resampling"][M] = crps_score(resampling_predictions[M], R, start=n_train)
        kernel_predictions[M] = (
            predictions[M] if update_fn is kernel_fn else
            enkf(parameter, R, K, M=M, update_fn=kernel_fn, seed=SEED)
        )
        scores["Kernel"][M] = crps_score(kernel_predictions[M], R, start=n_train)
        improvement = 100 * (1 - scores[M] / scores["Identity"][M])
        resampling_improvement = 100 * (1 - scores["Resampling"][M] / scores["Identity"][M])
        print(f"M={M}: CRPS = {scores[M]:.8g}; identity CRPS = {scores['Identity'][M]:.8g}; "
              f"improvement = {improvement:.3f}%; resampling CRPS = {scores['Resampling'][M]:.8g}; "
              f"resampling improvement = {resampling_improvement:.3f}%; kernel CRPS = {scores['Kernel'][M]:.8g}")

    score_path = ROOT / "results" / f"{output_prefix}prediction_scores.csv"
    score_path.parent.mkdir(parents=True, exist_ok=True)
    with score_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["method", "M", "CRPS", "start", "end", "k", "seed"])
        for M in predictions:
            writer.writerow([update_name, M, scores[M], n_train, R.size - 1, K, SEED])
            writer.writerow(["IdentityUpdate", M, scores["Identity"][M], n_train, R.size - 1, K, SEED])
            if update_fn is not resampling_fn:
                writer.writerow(["ResamplingUpdate (k(v))", M, scores["Resampling"][M], n_train, R.size - 1, K, SEED])
            if update_fn is not kernel_fn:
                writer.writerow(["RegularizedKernelUpdate (logistic)", M, scores["Kernel"][M], n_train, R.size - 1, K, SEED])
        for name in ("AR1", "RandomPositive"):
            writer.writerow([name, "", scores[name], n_train, R.size - 1, K, SEED])
    print(f"Scores saved to: {score_path}")

    plot_rng = np.random.default_rng(SEED)
    enkf_row = int(plot_rng.integers(K))
    ar_row = int(plot_rng.integers(K))
    positive_row = int(plot_rng.integers(K))
    windows = [(n_train, "Full test interval")]
    if R.size - n_train > PLOT_ZOOM:
        windows.append((R.size - PLOT_ZOOM, f"Last {PLOT_ZOOM} test observations"))
    fig, axes = plt.subplots(len(windows), 1, figsize=(13, 3.2 * len(windows) + 1.5), squeeze=False)
    for ax, (start, title) in zip(axes[:, 0], windows):
        time = np.arange(start, R.size)
        ax.plot(time, R[start:], color="#252525", linewidth=0.9, alpha=0.8, label="Observed return")
        ax.plot(time, predictions[PLOT_M][enkf_row, start:], color="#0072B2", linewidth=0.8, alpha=0.75,
                label=f"EnKF sample {enkf_row + 1} (M={PLOT_M})")
        ax.plot(time, identity_predictions[PLOT_M][enkf_row, start:], color="#8A63A8", linewidth=0.7, alpha=0.6,
                label=f"Identity sample {enkf_row + 1} (M={PLOT_M})")
        ax.plot(time, resampling_predictions[PLOT_M][enkf_row, start:], color="#B21C3F", linewidth=0.8, alpha=0.75,
                label=f"Resampling sample {enkf_row + 1} (M={PLOT_M})")
        ax.plot(time, kernel_predictions[PLOT_M][enkf_row, start:], color="#008B8B", linewidth=0.8, alpha=0.75,
                label=f"Logistic kernel sample {enkf_row + 1} (M={PLOT_M})")
        ax.plot(time, ar_predictions[ar_row, start:], color="#D55E00", linewidth=0.8, alpha=0.75,
                label=f"AR(1) sample {ar_row + 1}")
        ax.plot(time, positive_predictions[positive_row, start:], color="#14804A", linewidth=0.8, alpha=0.7,
                label=f"Positive uniform sample {positive_row + 1}")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_ylabel("Log return")
        ax.grid(alpha=0.18)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0, 0].legend(loc="upper left", ncol=2, fontsize=9)
    axes[-1, 0].set_xlabel("Return index")
    fig.suptitle(f"{dataset_name} | EnKF update: {update_name}", y=0.98, fontsize=14)
    fig.text(0.5, 0.915,
             f"Full-test ensemble CRPS: EnKF (M={PLOT_M}) = {scores[PLOT_M]:.8g}   |   AR(1) = {scores['AR1']:.8g}\n"
             f"Resampling (M={PLOT_M}) = {scores['Resampling'][PLOT_M]:.8g}   |   Logistic kernel = {scores['Kernel'][PLOT_M]:.8g}\n"
             f"Identity (M={PLOT_M}) = {scores['Identity'][PLOT_M]:.8g}   |   Positive uniform = {scores['RandomPositive']:.8g}   |   M=1 = {scores[1]:.8g}\n"
             f"{R.size - n_train:,} test observations; {K} forecast samples per time; lower CRPS is better",
             ha="center", va="center", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.86))
    figure_path = ROOT / "png" / f"{output_prefix}enkf_ar1_prediction_comparison.png"
    figure_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(figure_path, dpi=180)
    print(f"Figure saved to: {figure_path}")
    html_path = save_prediction_html(
        R, predictions, ar_predictions, scores,
        ROOT / "results" / f"{output_prefix}enkf_ar1_prediction_viewer.html",
        start=n_train, M=PLOT_M, seed=SEED, update_name=update_name,
        random_predictions=positive_predictions, random_upper=positive_upper,
        identity_scores=scores["Identity"], dataset_name=dataset_name,
        resampling_predictions=resampling_predictions, resampling_scores=scores["Resampling"],
        kernel_predictions=kernel_predictions, kernel_scores=scores["Kernel"],
    )
    print(f"Interactive viewer saved to: {html_path}")
    if not SHOW_PLOT:
        plt.close(fig)

    return {
        "R": R,
        "S": S,
        "parameter": parameter,
        "predictions": predictions,
        "ar_parameter": ar_parameter,
        "ar_predictions": ar_predictions,
        "positive_predictions": positive_predictions,
        "scores": scores,
        "resampling_predictions": resampling_predictions,
        "kernel_predictions": kernel_predictions,
        "figure": fig,
    }


def main():
    with CSV_PATH.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        if PRICE_COLUMN not in (reader.fieldnames or []):
            raise ValueError(f"CSV does not contain the price column {PRICE_COLUMN}")
        P = np.array([
            float(row[PRICE_COLUMN])
            for row in reader
            if row[PRICE_COLUMN].strip() not in {"", ".", "NA"}
        ])

    R, _, _ = data_initialization(P, epsilon=EPSILON)
    print(f"Prices: {P.size}")
    real_results = run_experiment(R)
    generation_parameter = real_results["parameter"].copy()
    simulated_R = sv_simulation(*generation_parameter, size=R.size, seed=SIMULATION_SEED)
    print(f"\nSV generation parameter [mu_r, mu_h, phi, q]: {generation_parameter}")
    print(f"SV data seed: {SIMULATION_SEED}; forecast seed: {SEED}")
    simulation_results = run_experiment(
        simulated_R, dataset_name="Simulated SV data", output_prefix="simulated_sv_"
    )
    simulation_results["generation_parameter"] = generation_parameter
    simulation_results["simulation_seed"] = SIMULATION_SEED

    returns_path = ROOT / "results" / "simulated_sv_returns.csv"
    with returns_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["index", "R", "S"])
        writer.writerows(zip(range(simulated_R.size), simulated_R, simulation_results["S"]))
    parameter_path = ROOT / "results" / "simulated_sv_parameters.csv"
    with parameter_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["source", "mu_r", "mu_h", "phi", "q", "data_seed", "forecast_seed"])
        writer.writerow(["generating", *generation_parameter, SIMULATION_SEED, SEED])
        writer.writerow(["fitted_to_simulated_training_data", *simulation_results["parameter"], SIMULATION_SEED, SEED])
    print(f"Simulated returns saved to: {returns_path}")
    print(f"Generating and fitted parameters saved to: {parameter_path}")

    print("\nDataset comparison (test CRPS; lower is better)")
    for name, result in (("Real data", real_results), ("Simulated SV data", simulation_results)):
        score = result["scores"]
        improvement = 100 * (1 - score[PLOT_M] / score["Identity"][PLOT_M])
        print(f"{name}: M={PLOT_M}; EnKF={score[PLOT_M]:.8g}; "
              f"resampling={score['Resampling'][PLOT_M]:.8g}; "
              f"kernel={score['Kernel'][PLOT_M]:.8g}; "
              f"identity={score['Identity'][PLOT_M]:.8g}; AR(1)={score['AR1']:.8g}; "
              f"improvement over identity={improvement:.3f}%")

    comparison_fig, comparison_axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for ax, (name, result) in zip(comparison_axes, (("Real data", real_results), ("Simulated SV data", simulation_results))):
        score = result["scores"]
        sizes = sorted(result["predictions"])
        ax.plot(sizes, [score[M] for M in sizes], marker="o", color="#0072B2", label="Selected update")
        ax.plot(sizes, [score["Resampling"][M] for M in sizes], marker="^", color="#B21C3F", label="Resampling (k(v))")
        ax.plot(sizes, [score["Kernel"][M] for M in sizes], marker="D", color="#008B8B", label="Logistic kernel")
        ax.plot(sizes, [score["Identity"][M] for M in sizes], marker="s", color="#8A63A8", label="Identity update")
        ax.axhline(score["AR1"], color="#D55E00", linestyle="--", label="AR(1)")
        ax.set_xscale("log")
        ax.set_xticks(sizes, labels=[str(M) for M in sizes])
        ax.minorticks_off()
        ax.set_xlabel("Ensemble size M")
        ax.set_ylabel("Test CRPS (lower is better)")
        ax.set_title(name)
        ax.grid(alpha=0.18)
        ax.legend(fontsize=9)
    comparison_fig.tight_layout()
    comparison_path = ROOT / "png" / "ensemble_size_crps_comparison.png"
    comparison_fig.savefig(comparison_path, dpi=180)
    print(f"Ensemble-size comparison saved to: {comparison_path}")

    if SHOW_PLOT:
        plt.show()
        plt.close(real_results["figure"])
        plt.close(simulation_results["figure"])
    plt.close(comparison_fig)

    return (
        P, R, real_results["S"], real_results["parameter"], real_results["predictions"],
        real_results["ar_parameter"], real_results["ar_predictions"],
        real_results["positive_predictions"], real_results["scores"], simulation_results,
    )


if __name__ == "__main__":
    P, R, S, parameter, predictions, ar_parameter, ar_predictions, positive_predictions, scores, simulation_results = main()
