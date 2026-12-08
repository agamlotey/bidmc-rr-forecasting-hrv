# Forecasting RR Intervals and Deriving HRV: LSTM vs GRU vs Transformer

Detecting heartbeats in ICU ECG recordings, forecasting the next 10 RR intervals from the last 30, and checking how well heart rate variability (HRV) survives forecasting.

**Author:** Agampreet Kaur

## Dataset

**BIDMC PPG and Respiration Dataset v1.0.0** (PhysioNet), included in `data/bidmc-ppg-and-respiration-dataset-1.0.0/bidmc_csv/`.
53 ICU recordings, 8 minutes each, sampled at 125 Hz. Per record there are `_Signals.csv` (respiration, PPG, ECG leads), `_Numerics.csv` (monitor HR, RR, SpO2), `_Breaths.csv` and `_Fix.txt`. ECG lead II is used.

Source: https://physionet.org/content/bidmc/1.0.0/ (Open Data Commons Attribution License v1.0).

## Pipeline

1. **R-peak detection:** Pan-Tompkins style (5-15 Hz band-pass, derivative, squaring, smoothing, peak search).
2. **RR series cleaning:** artifacts (outside 0.3-2.0 s or >20% off the local median) are interpolated; records with >15% artifacts are dropped.
3. **Patient-wise split:** 70 / 15 / 15 % of patients for train / val / test.
4. **Models:** LSTM, GRU and Transformer (hidden size 64), direct 10-step forecast with a residual output (predict change from last RR), Huber loss.
5. **HRV:** Mean HR, SDNN, RMSSD, pNN50 computed from true vs forecasted RR.

## Results (8 unseen test patients)

| Model | Parameters | Train time | MAE next beat | MAE 10 beats | RMSE 10 beats |
|---|---|---|---|---|---|
| Persistence | 0 | 0 s | 11.63 ms | 20.08 ms | 56.90 ms |
| Moving average | 0 | 0 s | 16.69 ms | 17.67 ms | 44.45 ms |
| LSTM | 51,082 | 66 s | 15.22 ms | 19.56 ms | 53.03 ms |
| GRU | 38,474 | 30 s | 12.67 ms | 17.76 ms | 45.88 ms |
| Transformer | 69,642 | 122 s | 12.54 ms | 17.79 ms | 48.93 ms |

- R-peak detector matches the bedside monitor HR within 0.72 bpm on average.
- GRU and Transformer tie on accuracy; GRU is smallest and ~4x faster to train.
- Mean HR and SDNN are preserved well after forecasting; RMSSD and pNN50 are underestimated by every model, because beat-to-beat noise cannot be forecast.

## Files

| File | Description |
|---|---|
| `RR_Forecasting_HRV.ipynb` | Full notebook with outputs |
| `RR_Forecasting_HRV_Report.pdf` / `.docx` | Written report |
| `data/` | BIDMC dataset (CSV version) |

## How to run

```bash
pip install numpy pandas matplotlib scipy torch jupyter
jupyter notebook RR_Forecasting_HRV.ipynb
```
