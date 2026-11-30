import argparse
import csv
import json
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from config import DATA_DIR, ROOT, ExperimentConfig, SVParameters
from data_io import load_fred_prices, prices_to_returns
from models import simulate_sv
from plotting import draw_setup


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", choices=("setup", "data"), default="setup")
    parser.add_argument("--seed", type=int, default=70101)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--data", type=Path, default=DATA_DIR / "DEXUSUK.csv")
    parser.add_argument("--column", default="DEXUSUK")
    parser.add_argument("--output-root", type=Path, default=ROOT)
    args = parser.parse_args()
    config = ExperimentConfig(seed=args.seed, n_steps=args.steps)
    params = SVParameters()
    result_dir = args.output_root / "results"
    figure_dir = args.output_root / "png"
    result_dir.mkdir(parents=True, exist_ok=True)
    figure_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(config.seed)
    if args.task == "setup":
        latent, returns = simulate_sv(params, config.n_steps, rng)
        np.savez_compressed(result_dir / "sv_setup.npz", latent=latent, returns=returns)
        fig, _ = draw_setup(returns, latent=latent)
        summary = {"status": "simulation_setup_only", "config": asdict(config), "simulation_parameters": asdict(params)}
        name = "sv_setup"
    else:
        dates, prices, metadata = load_fred_prices(args.data, args.column)
        return_dates, returns, gaps = prices_to_returns(dates, prices)
        with (result_dir / "DEXUSUK_returns.csv").open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("observation_date", "log_return", "calendar_gap_days"))
            writer.writerows(zip(return_dates.astype(str), returns, gaps))
        fig, _ = draw_setup(returns, dates=return_dates)
        summary = {"status": "real_data_preparation_only", "source_file": str(args.data.resolve()), "first_price_date": str(dates[0]), "last_price_date": str(dates[-1]), "price_count": int(prices.size), "return_count": int(returns.size), "returns_spanning_multiple_calendar_days": int(np.sum(gaps > 1)), **metadata}
        name = "data_overview"
    fig.savefig(figure_dir / f"{name}.png", dpi=160)
    plt.close(fig)
    (result_dir / f"{name}_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Results: {result_dir.resolve()}")
    print(f"Figures: {figure_dir.resolve()}")
    print("Filter methods are implementation templates; no filtering or benchmark results were generated.")


if __name__ == "__main__":
    main()
