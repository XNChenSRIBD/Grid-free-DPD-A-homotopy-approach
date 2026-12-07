# Grid-Free Direct Position Determination via Homotopy Optimization

This repository provides localization visualizations and localization-error distribution plots.

## Algorithms

- **Vanilla**: maximum-likelihood DPD using grid search.
- **Contextual**: DPD using path-loss information.
- **LRMC**: DPD using low-rank matrix completion.
- **Homotopy**: continuous DPD using homotopy optimization.

## Parameters

| Parameter | 200 m × 200 m | 1 km × 1 km |
|---|---|---|
| Source position (m) | (−27.35, −16.42) | (−136.75, −82.10) |
| Receiver positions (m) | (−95, 31), (−59, −81), (59, −81), (95, 31), (0, 100) | (−475, 155), (−295, −405), (295, −405), (475, 155), (0, 500) |
| Snapshots | 512 | 512 |
| Cyclic prefix (samples) | 16 | 64 |
| Search grid | 101 × 101; 2 m spacing | 101 × 101; 10 m spacing |
| Initial smoothing parameter | 24 | 250 |
| Monte Carlo trials per SNR | 100 | 50 |
| Visualization observation seed | 20260927 | 20260924 |
| Visualization initialization seed | [20261206, 200, 1] | [20261206, 1000, 1] |

Shared settings:

- **Signal**: CP-OFDM with QPSK modulation, a 128-point FFT, 101 active subcarriers, a 12.8 MHz sampling rate, and a 10 MHz frequency span.
- **Channel**: path-loss exponent 2 and log-amplitude shadowing variance 0.003.
- **SNR reference**: received useful-window signal power at receiver 1 divided by the common noise variance.
- **Initialization**: uniform random sampling by area within the receiver convex hull.
- **Visualization SNR**: −15 dB.
- **Error-distribution SNRs**: −20, −15, and −10 dB.
- **Contextual**: 99% amplitude-ratio interval, MM tolerance 1e−7, and at most 500 updates per grid point.
- **LRMC**: 30% of grid points, 50 SVT-ADMM iterations, and penalty parameter 0.05.
- **Homotopy step length**: Barzilai–Borwein steps with Armijo backtracking.
- **Homotopy stopping tolerance**: normalized projected-gradient residual 1e−4; at most 2,000 updates per corrector.
- **Continuation tolerance**: 0.001 times the receiver convex-hull diameter.
- **Armijo parameters**: sufficient-increase coefficient 1e−4, backtracking factor 0.5, and at most 30 trials.

## Installation

```bash
pip install -r requirements.txt
```

## Localization visualization

```bash
python demo_200m.py
python demo_1km.py
```

Each demo plots the DPD landscape, receivers, source, initial position, and estimates from all four methods. Estimated positions, localization errors, and complete-method runtimes are saved with the observation.

![200 m localization visualization](landscape_200m.png)

![1 km localization visualization](landscape_1km.png)

## Localization-error distributions

Run the six Monte Carlo setups:

```bash
python run_mc.py configs/200m_snr_m20.json
python run_mc.py configs/200m_snr_m15.json
python run_mc.py configs/200m_snr_m10.json
python run_mc.py configs/1km_snr_m20.json
python run_mc.py configs/1km_snr_m15.json
python run_mc.py configs/1km_snr_m10.json
```

Each setup produces separate probability-density histograms of localization error, saved as vector PDF and 600 dpi PNG files in `figures/`. Estimates, errors, and runtimes are saved as JSON and CSV files in `results/`.

To plot saved results:

```bash
python run_mc.py configs/200m_snr_m20.json --plot-only
```

### 200 m × 200 m

| Method | −20 dB | −15 dB | −10 dB |
|---|---|---|---|
| Vanilla | ![Vanilla, 200 m, −20 dB](figures/200m_snr_m20_vanilla_error_pdf.png) | ![Vanilla, 200 m, −15 dB](figures/200m_snr_m15_vanilla_error_pdf.png) | ![Vanilla, 200 m, −10 dB](figures/200m_snr_m10_vanilla_error_pdf.png) |
| Contextual | ![Contextual, 200 m, −20 dB](figures/200m_snr_m20_contextual_error_pdf.png) | ![Contextual, 200 m, −15 dB](figures/200m_snr_m15_contextual_error_pdf.png) | ![Contextual, 200 m, −10 dB](figures/200m_snr_m10_contextual_error_pdf.png) |
| LRMC | ![LRMC, 200 m, −20 dB](figures/200m_snr_m20_lrmc_error_pdf.png) | ![LRMC, 200 m, −15 dB](figures/200m_snr_m15_lrmc_error_pdf.png) | ![LRMC, 200 m, −10 dB](figures/200m_snr_m10_lrmc_error_pdf.png) |
| Homotopy | ![Homotopy, 200 m, −20 dB](figures/200m_snr_m20_homotopy_error_pdf.png) | ![Homotopy, 200 m, −15 dB](figures/200m_snr_m15_homotopy_error_pdf.png) | ![Homotopy, 200 m, −10 dB](figures/200m_snr_m10_homotopy_error_pdf.png) |

### 1 km × 1 km

| Method | −20 dB | −15 dB | −10 dB |
|---|---|---|---|
| Vanilla | ![Vanilla, 1 km, −20 dB](figures/1km_snr_m20_vanilla_error_pdf.png) | ![Vanilla, 1 km, −15 dB](figures/1km_snr_m15_vanilla_error_pdf.png) | ![Vanilla, 1 km, −10 dB](figures/1km_snr_m10_vanilla_error_pdf.png) |
| Contextual | ![Contextual, 1 km, −20 dB](figures/1km_snr_m20_contextual_error_pdf.png) | ![Contextual, 1 km, −15 dB](figures/1km_snr_m15_contextual_error_pdf.png) | ![Contextual, 1 km, −10 dB](figures/1km_snr_m10_contextual_error_pdf.png) |
| LRMC | ![LRMC, 1 km, −20 dB](figures/1km_snr_m20_lrmc_error_pdf.png) | ![LRMC, 1 km, −15 dB](figures/1km_snr_m15_lrmc_error_pdf.png) | ![LRMC, 1 km, −10 dB](figures/1km_snr_m10_lrmc_error_pdf.png) |
| Homotopy | ![Homotopy, 1 km, −20 dB](figures/1km_snr_m20_homotopy_error_pdf.png) | ![Homotopy, 1 km, −15 dB](figures/1km_snr_m15_homotopy_error_pdf.png) | ![Homotopy, 1 km, −10 dB](figures/1km_snr_m10_homotopy_error_pdf.png) |
