"""Reconstruct the saved fixed-signal, 512-snapshot Monte Carlo inputs."""

from pathlib import Path

import numpy as np


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
FFT_SIZE = 128
ACTIVE_BINS = np.arange(-50, 51)
ORIGINAL_SNAPSHOTS = 128


def _propagate(tx_time, delays_s, sample_rate_hz, prefix_symbols, snapshots, cp_length):
    """Retain the original N-point interpolation and CP-stream indexing."""
    tx_time = np.asarray(tx_time, dtype=np.complex128)
    delays_s = np.asarray(delays_s, dtype=float)
    fft_size = tx_time.shape[1]
    symbol_length = fft_size + cp_length
    spectrum = np.fft.fft(tx_time, axis=1, norm="ortho")
    signed_bins = np.fft.fftfreq(fft_size) * fft_size
    start = prefix_symbols * symbol_length
    count = snapshots * symbol_length
    received = np.empty((snapshots, symbol_length, len(delays_s)), dtype=np.complex128)
    for station, delay in enumerate(delays_s * sample_rate_hz):
        integer_delay = int(np.ceil(delay))
        fractional_advance = integer_delay - delay
        phase = np.exp(2j * np.pi * signed_bins * fractional_advance / fft_size)
        interpolated = np.fft.ifft(spectrum * phase[None, :], axis=1, norm="ortho")
        stream = np.concatenate((interpolated[:, -cp_length:], interpolated), axis=1).ravel()
        first = start - integer_delay
        last = first + count
        if first < 0 or last > stream.size:
            raise ValueError("Insufficient source symbols for the receive window")
        received[:, :, station] = stream[first:last].reshape(snapshots, symbol_length)
    return received


def prepare_scene(config, template_path=None):
    """Load the bundled 128-snapshot template and append its fixed QPSK symbols."""
    if int(config["snapshots"]) != 512:
        raise ValueError("The bundled MC input protocol uses exactly 512 snapshots")
    if int(config["reference_station_1based"]) != 1:
        raise ValueError("The saved reference powers belong to receiver 1")
    path = Path(template_path) if template_path is not None else REPOSITORY_ROOT / config["template"]
    with np.load(path, allow_pickle=False) as archive:
        template = {name: archive[name].copy() for name in archive.files}
    prefix_symbols = int(template["prefix_symbols"])
    original_time = np.asarray(template["tx_time"], dtype=np.complex128)
    original_frequency = np.asarray(template["tx_frequency"], dtype=np.complex128)
    if prefix_symbols != 1 or original_time.shape != (129, FFT_SIZE):
        raise ValueError("The fixture must contain the original 129 source symbols")
    if original_frequency.shape != original_time.shape:
        raise ValueError("The fixture time/frequency symbol dimensions disagree")

    append_count = int(config["snapshots"]) - ORIGINAL_SNAPSHOTS
    rng = np.random.default_rng(np.random.SeedSequence([20261206, 512, 1]))
    real = 2 * rng.integers(0, 2, size=(append_count, len(ACTIVE_BINS))) - 1
    imag = 2 * rng.integers(0, 2, size=(append_count, len(ACTIVE_BINS))) - 1
    appended_frequency = np.zeros((append_count, FFT_SIZE), dtype=np.complex128)
    appended_frequency[:, ACTIVE_BINS % FFT_SIZE] = (real + 1j * imag) / np.sqrt(2.0)
    tx_time = np.vstack((original_time, np.fft.ifft(appended_frequency, axis=1, norm="ortho")))

    sensors = np.asarray(config["sensors_m"], dtype=float)
    truth = np.asarray(config["truth_m"], dtype=float)
    distances = np.linalg.norm(truth - sensors, axis=1)
    delays = distances / float(config["c0_m_s"])
    attenuation = distances ** -1 * np.exp(template["log_shadow"]) * np.exp(1j * template["channel_phase_rad"])
    cp_length = int(config["cp_length"])
    delayed = _propagate(tx_time, delays, float(config["sample_rate_hz"]), prefix_symbols,
                         int(config["snapshots"]), cp_length)
    clean = delayed * attenuation[None, None, :]
    reference_power = float(template[f"reference_power_{config['scale']}"])
    return {
        "clean_with_cp": clean,
        "frequencies_hz": ACTIVE_BINS * float(config["sample_rate_hz"]) / FFT_SIZE,
        "sensors_m": sensors,
        "truth_m": truth,
        "reference_power": reference_power,
        "cp_length": cp_length,
        "snapshots": int(config["snapshots"]),
    }


def generate_observation(config, trial, prepared=None, template_path=None):
    """Return one saved-protocol covariance; noise is paired across SNR setups."""
    trial = int(trial)
    if trial < 1 or trial > int(config["trials"]):
        raise ValueError("trial must be a one-based trial number in this setup")
    scene = prepare_scene(config, template_path) if prepared is None else prepared
    scale = config["scale"]
    if scale == "200m":
        original_seed = [20260920, 92671, trial - 1]
        appended_seed = [20261206, 512, 200, 2, trial - 1]
    elif scale == "1km":
        original_seed = [20260920, 1001, 0, trial - 1]
        appended_seed = [20261206, 512, 2, trial - 1]
    else:
        raise ValueError(f"Unknown scene scale: {scale}")
    symbol_length = FFT_SIZE + scene["cp_length"]
    stations = len(scene["sensors_m"])
    blocks = []
    for count, seed in [(ORIGINAL_SNAPSHOTS, original_seed),
                        (scene["snapshots"] - ORIGINAL_SNAPSHOTS, appended_seed)]:
        shape = (count, symbol_length, stations)
        rng = np.random.default_rng(np.random.SeedSequence(seed))
        blocks.append((rng.standard_normal(shape) + 1j * rng.standard_normal(shape)) / np.sqrt(2.0))
    noise = np.concatenate(blocks, axis=0)
    snr_db = float(config["snr_db"])
    if scale == "1km" and snr_db == -20.0:
        variance = (scene["reference_power"] / (10.0 ** (-15.0 / 10.0))) * (10.0 ** (5.0 / 10.0))
    else:
        variance = scene["reference_power"] / (10.0 ** (snr_db / 10.0))
    received = scene["clean_with_cp"] + np.sqrt(variance) * noise
    received_frequency = np.fft.fft(received[:, scene["cp_length"]:, :], axis=1, norm="ortho")
    active_received = received_frequency[:, ACTIVE_BINS % FFT_SIZE, :].transpose(1, 0, 2)
    covariance = np.einsum("kjm,kjn->kmn", active_received, active_received.conj(), optimize=True) / scene["snapshots"]
    return {
        "covariance": covariance,
        "frequencies_hz": scene["frequencies_hz"],
        "sensors_m": scene["sensors_m"],
        "truth_m": scene["truth_m"],
        "trial": np.asarray(trial),
        "snr_db": np.asarray(snr_db),
        "noise_variance": np.asarray(variance),
        "snapshots": np.asarray(scene["snapshots"]),
        "original_noise_seed": np.asarray(original_seed),
        "appended_noise_seed": np.asarray(appended_seed),
    }
