"""Inference adapters that preserve the project's saved-model conventions."""
from __future__ import annotations

import numpy as np


def lstm_predict(models, tws, extra, months, target_index, train_mask, static):
    """Exact per-cell LSTM feature construction for one selected cell, in cm."""
    import torch
    # These statistics are calculated only from the stored training months, exactly as the source script.
    month = np.asarray(months, dtype=int)
    clim = np.array([np.nanmean(tws[train_mask & (month == m)]) for m in range(1, 13)])
    change = np.r_[np.nan, np.diff(tws)]
    scale = max(float(np.nanstd(change[train_mask])), 0.5)
    if target_index < 13 or not np.isfinite(change[target_index - 12:target_index + 1]).all():
        raise ValueError("Selected target lacks the required complete 12-month history.")
    angle = 2 * np.pi * (month - 1) / 12
    rows = np.column_stack([change[target_index - 12:target_index] / scale,
                            np.sin(angle[target_index - 12:target_index]),
                            np.cos(angle[target_index - 12:target_index]),
                            np.full(12, static, dtype=np.float32)])
    if extra is not None:
        e = np.asarray(extra)
        eclim = np.stack([np.nanmean(e[train_mask & (month == m)], axis=0) for m in range(1, 13)])
        ea = e - eclim[month - 1]
        ez = ea / np.maximum(np.nanstd(ea[train_mask], axis=0), 1e-6)
        rows = np.column_stack([rows, ez[target_index - 12:target_index]])
    x = torch.tensor(rows[None], dtype=torch.float32)
    mf = torch.tensor([[np.sin(angle[target_index]), np.cos(angle[target_index])]], dtype=torch.float32)
    mus, variances = [], []
    with torch.inference_mode():
        for model in models:
            mu, logvar = model(x, mf)
            mus.append(float(mu.item()))
            variances.append(float(logvar.exp().item()))
    mus, variances = np.asarray(mus), np.asarray(variances)
    return {"prediction_cm": float(tws[target_index - 1] + mus.mean() * scale),
            "aleatoric_var_cm2": float(variances.mean() * scale**2),
            "epistemic_var_cm2": float(mus.var() * scale**2)}


def transformer_predict(model, run, values, months, target_index):
    import torch
    if target_index < run["history_months"]:
        raise ValueError("Selected target lacks the required 12-month history.")
    mean, scale = np.asarray(run["mean"], dtype=np.float32), np.asarray(run["scale"], dtype=np.float32)
    history = (values[target_index - 12:target_index] - mean) / scale
    if not np.isfinite(history).all():
        raise ValueError("Selected target has missing source observations in its input history.")
    m = np.asarray(months)[target_index - 12:target_index]
    angle = 2 * np.pi * (m - 1) / 12
    x = np.column_stack([history, np.sin(angle), np.cos(angle)]).astype("float32")
    with torch.inference_mode():
        z = float(model(torch.from_numpy(x[None])).item())
    return float(z * scale[0] + mean[0])


def convlstm_predict(model, checkpoint, features):
    import torch
    norm = checkpoint["normalization"]
    channels = checkpoint["channels"]
    mean = np.asarray(norm["mean"], dtype="float32")
    std = np.asarray(norm["std"], dtype="float32")
    x = (np.asarray(features, dtype="float32")[:, channels] - mean[channels, None, None]) / std[channels, None, None]
    with torch.inference_mode():
        pred_z = model(torch.from_numpy(np.nan_to_num(x)[None])).squeeze().numpy()
    return pred_z * std[0] + mean[0]


def tcn_predict(model, spec, feature_window):
    """Saved TCN inference: normalized output converted back to TWSA cm."""
    import torch
    x = torch.as_tensor(feature_window[None], dtype=torch.float32)
    with torch.inference_mode():
        scaled = float(model(x).item())
    scaling = spec["scaling_train_validation"]
    return scaled * scaling["tws_std_cm"] + scaling["tws_mean_cm"]
