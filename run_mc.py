"""Run or replot one of the six saved-protocol Monte Carlo setups."""

import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path, help="Setup JSON, for example configs/200m_snr_m20.json")
    parser.add_argument("--plot-only", action="store_true", help="Plot the complete saved raw table without solving")
    parser.add_argument("--output-dir", type=Path, help="Raw results directory; defaults to results/<setup>")
    arguments = parser.parse_args()
    # Set before NumPy/SciPy import so all four timings use one BLAS thread.
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[name] = "1"
    from function.mc_experiment import run_experiment
    config = json.loads(arguments.config.read_text(encoding="utf-8"))
    paths = run_experiment(config, output_dir=arguments.output_dir, plot_only=arguments.plot_only)
    print(json.dumps({"setup": config["setup"], "figures": paths}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
