"""Probabilistic interval calibration and sharpness metrics for forecasting evaluation.

Computes empirical Prediction Interval Coverage Probability (PICP),
Normalized Mean Prediction Interval Width (NMPIW), Winkler Score,
and multi-level calibration reliability curves from GluonTS SampleForecast objects.
"""

from typing import Dict, List, Sequence, Tuple

import numpy as np


def extract_horizon_arrays(
    tss: Sequence,
    forecasts: Sequence,
) -> Tuple[np.ndarray, np.ndarray]:
    """Align ground-truth horizon targets and forecast sample arrays.

    Returns
    -------
    y_true : np.ndarray, shape (N, H)
        Ground-truth values over the forecast horizon for each evaluation window.
    samples : np.ndarray, shape (N, S, H)
        Forecast samples for each evaluation window.
    """
    y_list = []
    s_list = []
    for ts, fc in zip(tss, forecasts):
        samp = np.asarray(fc.samples, dtype=np.float64)
        if samp.ndim == 3 and samp.shape[-1] == 1:
            samp = samp[..., 0]
        elif samp.ndim == 3:
            # Multivariate (S, H, D) -> flatten D into independent series entries
            S, H, D = samp.shape
            vals = np.asarray(ts.values, dtype=np.float64)[-H:]  # (H, D)
            for d in range(D):
                y_list.append(vals[:, d])
                s_list.append(samp[:, :, d])
            continue
        H = samp.shape[-1]
        vals = np.asarray(ts.values, dtype=np.float64).squeeze()
        y_list.append(vals[-H:])
        s_list.append(samp)

    y_true = np.stack(y_list, axis=0)      # (N, H)
    samples = np.stack(s_list, axis=0)     # (N, S, H)
    return y_true, samples


def compute_calibration_metrics(
    tss: Sequence,
    forecasts: Sequence,
    nominal_levels: Sequence[float] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9),
) -> Tuple[Dict[str, float], List[Dict[str, float]]]:
    """Compute interval coverage, width, Winkler score, and reliability curve.

    Parameters
    ----------
    tss : sequence of pd.DataFrame/Series
        Ground-truth time series from GluonTS make_evaluation_predictions.
    forecasts : sequence of SampleForecast
        Probabilistic sample forecasts from GluonTS make_evaluation_predictions.
    nominal_levels : sequence of float
        Central prediction interval levels p in (0, 1) for reliability curve.

    Returns
    -------
    summary : dict[str, float]
        Scalar summary metrics: PICP_90, PICP_50, NMPIW_90, Winkler_90, Winkler_90_raw, ACE.
    curve : list[dict[str, float]]
        Per-level empirical coverage, normalized width, and Winkler score.
    """
    y_true, samples = extract_horizon_arrays(tss, forecasts)
    scale = float(np.mean(np.abs(y_true)))
    if scale < 1e-12:
        scale = 1.0

    curve: List[Dict[str, float]] = []
    abs_cal_errors: List[float] = []
    metrics_by_level: Dict[float, Dict[str, float]] = {}

    for p in nominal_levels:
        alpha = 1.0 - float(p)
        low_q = alpha / 2.0
        high_q = 1.0 - alpha / 2.0
        lo = np.quantile(samples, low_q, axis=1)   # (N, H)
        hi = np.quantile(samples, high_q, axis=1)  # (N, H)

        covered = (y_true >= lo) & (y_true <= hi)
        picp = float(np.mean(covered))
        width = hi - lo
        mpiw_raw = float(np.mean(width))
        nmpiw = mpiw_raw / scale

        below = np.maximum(lo - y_true, 0.0)
        above = np.maximum(y_true - hi, 0.0)
        winkler_raw = float(np.mean(width + (2.0 / alpha) * (below + above)))
        winkler_norm = winkler_raw / scale

        rec = {
            "nominal_level": float(p),
            "empirical_coverage": picp,
            "calibration_error": picp - float(p),
            "nmpiw": nmpiw,
            "winkler_norm": winkler_norm,
            "winkler_raw": winkler_raw,
        }
        curve.append(rec)
        metrics_by_level[round(float(p), 2)] = rec
        abs_cal_errors.append(abs(picp - float(p)))

    m90 = metrics_by_level[0.9]
    m50 = metrics_by_level[0.5]
    summary = {
        "PICP_90": m90["empirical_coverage"],
        "PICP_50": m50["empirical_coverage"],
        "NMPIW_90": m90["nmpiw"],
        "Winkler_90": m90["winkler_norm"],
        "Winkler_90_raw": m90["winkler_raw"],
        "ACE": float(np.mean(abs_cal_errors)),
    }
    return summary, curve
