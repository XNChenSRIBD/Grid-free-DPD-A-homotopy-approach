"""Four-method localization demo in a 1 km x 1 km scene."""

from pathlib import Path
from datetime import datetime, timezone
import os
import time
import traceback
import warnings
import numpy as np

from function.observation import generate_observation
from function.grid_methods import vanilla, contextual, lrmc
from function.homotopy import homotopy
from function.initialization import sample_uniform_hull
from function.plot_landscape import plot_landscape

snr_db = -15
seed = 20260924
snapshots = 512
initial_seed = [20261206, 1000, 1]
sensors = np.array([[-475., 155.], [-295., -405.], [295., -405.], [475., 155.], [0., 500.]])
truth = np.array([-136.75, -82.10])
half_width = 500.
axis = np.linspace(-half_width, half_width, 101)  # 10 m grid spacing
xx, yy = np.meshgrid(axis, axis)
points = np.column_stack((xx.ravel(), yy.ravel()))

covariance, frequencies = generate_observation(sensors, truth, cp_length=64,
                                               snr_db=snr_db, seed=seed, snapshots=snapshots)
initial = sample_uniform_hull(sensors, np.random.default_rng(np.random.SeedSequence(initial_seed)))
estimates = {}
runtimes_ms = {}
recorded_warnings = []
output = Path(__file__).resolve().parent
result_path = output / "results_1km.npz"
started_at = datetime.now(timezone.utc).isoformat()


def save_results(status, error=""):
    temporary = result_path.with_suffix(".tmp.npz")
    np.savez(temporary, sensors=sensors, truth=truth, covariance=covariance,
             frequencies=frequencies, snr_db=snr_db, seed=seed, snapshots=snapshots,
             initial=initial, initial_seed=initial_seed, alpha0=250., tau=.001,
             grid_axis=axis, half_width=half_width, started_at=started_at,
             solver_commit="d8e43d0bc7bbe06dc7aff0f349bfdb939fbf6a92",
             status=status, completed_methods=np.asarray(list(estimates)),
             expected_methods=4, warnings=np.asarray(recorded_warnings), error=error,
             **estimates, **{f"runtime_{name}_ms": elapsed for name, elapsed in runtimes_ms.items()})
    with np.load(temporary, allow_pickle=False) as saved:
        for key in saved.files:
            saved[key]
    os.replace(temporary, result_path)


methods = {
    "Vanilla": lambda: vanilla(covariance, points, sensors, frequencies),
    "Contextual": lambda: contextual(covariance, points, sensors, frequencies),
    "LRMC": lambda: lrmc(covariance, points, xx.shape, sensors, frequencies, seed=seed),
    "Homotopy": lambda: homotopy(covariance, sensors, frequencies, alpha0=250.,
                                  initial=initial.copy(), tau=.001),
}
save_results("running")
try:
    for name, method in methods.items():
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            start = time.perf_counter()
            estimates[name] = method()
            runtimes_ms[name] = (time.perf_counter() - start) * 1000
        recorded_warnings.extend(f"{name}: {warning.message}" for warning in caught)
        save_results("running")
except BaseException:
    save_results("failed", traceback.format_exc())
    raise
save_results("solved")

print(f"Initial point ({initial[0]:.4f}, {initial[1]:.4f}) m; seed = {initial_seed}")
for name, point in estimates.items():
    print(f"{name:10s} ({point[0]:9.4f}, {point[1]:9.4f}) m; "
          f"error = {np.linalg.norm(point - truth):.4f} m; time = {runtimes_ms[name]:.2f} ms")

try:
    plot_landscape(covariance, sensors, frequencies, truth, estimates, runtimes_ms, axis, half_width,
                   output / "landscape_1km.png", snr_db, initial)
except BaseException:
    save_results("plot_failed", traceback.format_exc())
    raise
save_results("complete")
