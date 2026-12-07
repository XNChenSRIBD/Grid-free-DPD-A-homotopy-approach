"""Resumable four-method Monte Carlo runs using the existing estimators."""

import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import traceback
import warnings

import numpy as np

from .grid_methods import vanilla, contextual, lrmc
from .homotopy import homotopy
from .initialization import sample_uniform_hull
from .mc_observation import REPOSITORY_ROOT, prepare_scene, generate_observation


METHODS = ("Vanilla", "Contextual", "LRMC", "Homotopy")


def _now():
    return datetime.now(timezone.utc).isoformat()


def _save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    json.loads(temporary.read_text(encoding="utf-8"))
    temporary.replace(path)


def _save_observation(path, observation):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **observation)
    with np.load(temporary, allow_pickle=False) as archive:
        archive["covariance"]
        archive["initial_m"]
    temporary.replace(path)


def _save_raw(output, records):
    records.sort(key=lambda row: (int(row["trial"]), METHODS.index(row["method"])))
    # The JSON is the authoritative recovery file; CSV is a readable mirror.
    _save_json(output / "raw.json", records)
    temporary = output / "raw.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "trial", "method", "estimate_x_m", "estimate_y_m", "error_m", "runtime_ms",
            "initial_x_m", "initial_y_m", "warnings",
        ])
        writer.writeheader()
        for row in records:
            writer.writerow({
                "trial": row["trial"], "method": row["method"],
                "estimate_x_m": row["estimate"][0], "estimate_y_m": row["estimate"][1],
                "error_m": row["error_m"], "runtime_ms": row["runtime_ms"],
                "initial_x_m": row["initial_m"][0], "initial_y_m": row["initial_m"][1],
                "warnings": json.dumps(row["warnings"], ensure_ascii=False),
            })
    temporary.replace(output / "raw.csv")


def _load_records(output, config):
    path = output / "raw.json"
    records = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
    keys = [(int(row["trial"]), row["method"]) for row in records]
    if len(keys) != len(set(keys)):
        raise ValueError("The saved raw table contains duplicate trial/method identities")
    if any(trial < 1 or trial > int(config["trials"]) or method not in METHODS for trial, method in keys):
        raise ValueError("The saved raw table belongs to a different MC setup")
    return records


def _finish(config, output, records):
    expected = {(trial, method) for trial in range(1, int(config["trials"]) + 1) for method in METHODS}
    completed = {(int(row["trial"]), row["method"]) for row in records}
    if completed != expected:
        raise ValueError(f"Plotting requires all {len(expected)} saved results; found {len(completed)}")
    _save_raw(output, records)
    errors = {method: np.asarray([row["error_m"] for row in records if row["method"] == method])
              for method in METHODS}
    summary = {
        "setup": config["setup"], "snr_db": config["snr_db"],
        "trials_per_method": int(config["trials"]),
        "groups": [{"method": method, "n": len(errors[method]),
                    "mean_error_m": float(np.mean(errors[method])),
                    "median_error_m": float(np.median(errors[method])),
                    "mean_runtime_ms": float(np.mean([row["runtime_ms"] for row in records if row["method"] == method]))}
                   for method in METHODS],
    }
    _save_json(output / "summary.json", summary)
    from .plot_error_pdf import plot_error_pdf
    paths = {}
    for method in METHODS:
        outputs = plot_error_pdf(
            {method: errors[method]}, config["scene_label"], config["snr_db"],
            REPOSITORY_ROOT / "figures" / f"{config['setup']}_{method.lower()}_error_pdf")
        paths[method] = {suffix: str(path) for suffix, path in outputs.items()}
    return paths


def run_experiment(config, output_dir=None, plot_only=False):
    """Resume by trial/method identity, saving every estimate before any plot."""
    if tuple(config["methods"]) != METHODS:
        raise ValueError(f"The MC protocol requires methods in this order: {METHODS}")
    if int(config["grid_axis_points"]) != 101:
        raise ValueError("The saved comparison uses the fixed 101 x 101 grid")
    output = (Path(output_dir) if output_dir is not None else
              REPOSITORY_ROOT / "results" / config["setup"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    saved_config = output / "config.json"
    if saved_config.exists() and json.loads(saved_config.read_text(encoding="utf-8")) != config:
        raise ValueError("The output directory already contains a different configuration")
    _save_json(saved_config, config)
    records = _load_records(output, config)
    if plot_only:
        return _finish(config, output, records)

    completed = {(int(row["trial"]), row["method"]) for row in records}
    checkpoint_path = output / "checkpoint.json"
    previous = json.loads(checkpoint_path.read_text(encoding="utf-8")) if checkpoint_path.exists() else {}
    checkpoint = {"setup": config["setup"], "started_at": previous.get("started_at", _now()),
                  "status": "running", "expected_results": 4 * int(config["trials"]),
                  "completed_results": len(completed), "active_trial": None, "active_method": None}
    _save_raw(output, records)
    _save_json(checkpoint_path, checkpoint)
    sensors = np.asarray(config["sensors_m"], dtype=float)
    truth = np.asarray(config["truth_m"], dtype=float)
    axis = np.linspace(-float(config["half_width_m"]), float(config["half_width_m"]), 101)
    xx, yy = np.meshgrid(axis, axis)
    points = np.column_stack((xx.ravel(), yy.ravel()))
    prepared = None
    try:
        for trial in range(1, int(config["trials"]) + 1):
            pending = [method for method in METHODS if (trial, method) not in completed]
            if not pending:
                continue
            initial_seed = [int(config["initial_seed"]), int(config["scale_tag"]), trial]
            initial = sample_uniform_hull(sensors, np.random.default_rng(np.random.SeedSequence(initial_seed)))
            input_path = output / "inputs" / f"trial_{trial:03d}.npz"
            if input_path.exists():
                with np.load(input_path, allow_pickle=False) as archive:
                    observation = {name: archive[name].copy() for name in archive.files}
                if (int(observation["trial"]) != trial or float(observation["snr_db"]) != float(config["snr_db"])
                        or not np.array_equal(observation["initial_m"], initial)):
                    raise ValueError("The saved observation has a different trial, SNR, or initial point")
            else:
                if prepared is None:
                    prepared = prepare_scene(config)
                observation = generate_observation(config, trial, prepared=prepared)
                observation["initial_m"] = initial
                observation["initial_seed"] = np.asarray(initial_seed)
                _save_observation(input_path, observation)
            covariance, frequencies = observation["covariance"], observation["frequencies_hz"]
            lrmc_seed = int(config["lrmc_seed_base"]) + int(config["scale_tag"]) + trial
            calls = {
                "Vanilla": lambda: vanilla(covariance, points, sensors, frequencies),
                "Contextual": lambda: contextual(covariance, points, sensors, frequencies),
                "LRMC": lambda: lrmc(covariance, points, xx.shape, sensors, frequencies, seed=lrmc_seed),
                "Homotopy": lambda: homotopy(covariance, sensors, frequencies,
                                             alpha0=float(config["alpha0"]), initial=initial.copy(),
                                             tau=float(config["tau"])),
            }
            for method in pending:
                checkpoint.update(active_trial=trial, active_method=method, updated_at=_now())
                _save_json(checkpoint_path, checkpoint)
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    start = time.perf_counter()
                    estimate = calls[method]()
                    elapsed_ms = (time.perf_counter() - start) * 1000.0
                estimate = np.asarray(estimate, dtype=float)
                record = {"trial": trial, "method": method, "estimate": estimate.tolist(),
                          "error_m": float(np.linalg.norm(estimate - truth)), "runtime_ms": elapsed_ms,
                          "initial_m": initial.tolist(),
                          "warnings": [str(item.message) for item in caught]}
                records.append(record)
                _save_raw(output, records)
                completed.add((trial, method))
                checkpoint.update(completed_results=len(completed), updated_at=_now())
                _save_json(checkpoint_path, checkpoint)
                print(f"{config['setup']}: {len(completed)}/{checkpoint['expected_results']} "
                      f"trial={trial} method={method}", flush=True)
        checkpoint.update(status="solvers_complete", active_trial=None, active_method=None, updated_at=_now())
        _save_json(checkpoint_path, checkpoint)
        paths = _finish(config, output, records)
        checkpoint.update(status="complete", completed_at=_now(), figures=paths)
        _save_json(checkpoint_path, checkpoint)
        return paths
    except BaseException as error:
        _save_raw(output, records)
        failure = {"at": _now(), "trial": checkpoint["active_trial"], "method": checkpoint["active_method"],
                   "exception": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        _save_json(output / "exception.json", failure)
        checkpoint.update(status="interrupted" if isinstance(error, KeyboardInterrupt) else "error",
                          completed_results=len(records), updated_at=_now())
        _save_json(checkpoint_path, checkpoint)
        raise
