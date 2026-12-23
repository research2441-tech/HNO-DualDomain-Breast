# HNO-DualDomain-Breast

Python implementation of the framework described in Section 4 of

> M. Subramanian and T. Sathies Kumar, "Dual-Domain Reconstruction of Microwave
> Scattering Phase Anomalies and Infrared Thermal Diffusion Coefficients Using
> Hierarchical Neural Operators for Early Breast Malignancy Localization".

The code generates paired microwave and thermal simulations of numerical breast
phantoms, trains the dual-branch hierarchical neural operator and reports
reconstruction and localization metrics. No patient data are used, and the
software is not a diagnostic device.

## Scope

This is an implementation written from the equations in the article. It is not
the script that produced the values printed there, and it does not reproduce
those values. The article leaves several settings open (frequency, antenna
layout, grid, recording time, camera noise, network width). The choices made
here are marked `[assumed]` in `config.py`.

## Files

| File | Content |
|---|---|
| `config.py` | Tissue constants (Tables 1 and 2, Figure 4) and all settings |
| `phantom.py` | Random phantoms; diffusivity, Eq. (4) |
| `em_forward.py` | Microwave model, Eq. (1); phase anomaly, Eq. (2) |
| `thermal.py` | Pennes bioheat model, Eq. (3) |
| `inverse.py` | Regularized reconstructions, Eqs. (5) and (6) |
| `model.py` | Neural operator, fusion and classifier, Eqs. (7) to (10) |
| `metrics.py` | Phase error, Eq. (11), and localization scores |
| `make_dataset.py`, `data.py` | Data generation, noise, 700/150/150 split |
| `train.py`, `evaluate.py` | Training, testing, SNR sweep from 10 to 40 dB |
| `test_smoke.py` | Checks, including the field against the analytic solution |

## Use

```bash
pip install -r requirements.txt
python test_smoke.py
python make_dataset.py --out data.npz           # 1000 samples, about 1 min
python train.py --mode dual                     # 200 epochs by default
python train.py --mode microwave
python train.py --mode thermal
python train.py --mode dual --cnn               # CNN comparison
python evaluate.py hno_dual.pt hno_microwave.pt hno_thermal.pt cnn_dual.pt
```

One epoch takes about 26 s on two CPU cores; a GPU is not required.

## Modelling choices

- Two-dimensional, non-magnetic model at 1 GHz; Eq. (1) becomes a scalar
  Helmholtz equation. 8 transmitters, 16 receivers.
- The reference state is the same breast with nominal properties and no lesion.
- Perfusion is an effective value calibrated to the temperature rise in Table 1,
  so the suspicious region is warmer by construction.
- The electromagnetic operator in Eq. (6) is linearized by ridge regression on
  the training split.
- Eq. (5) is solved with an unknown heat-source map fitted jointly.

## Short reference run

15 epochs, seed 2026, SNR 25 dB, 150 test samples (74 malignant). Values are in
`results_15epochs.json`.

| Model | Phase MAE (deg) | Diffusivity MAE (1e-7 m2/s) | Localization accuracy | Sensitivity | Dice |
|---|---|---|---|---|---|
| Dual domain | 1.19 | 0.051 | 97.3 % | 95.9 % | 0.86 |
| Microwave only | 1.19 | 0.042 | 95.3 % | 90.5 % | 0.57 |
| Thermal only | 1.15 | 0.049 | 97.3 % | 94.6 % | 0.87 |

The columns "phase" and "diffusivity" come from the two branches, which are
trained in every mode; the mode changes only the classifier input. On this
simulated set the dual model does not exceed the thermal model.

The conventional solver of Eq. (6) reaches a phase MAE of 2.98 deg (correlation
0.41). Eq. (5) fits the temperature well (RMSE 0.01 deg C) but does not recover
the diffusivity map (MAE 0.23, correlation near zero), because a smooth
ten-minute thermogram with unknown heat sources constrains it only weakly.

## License

MIT, see `LICENSE`.
