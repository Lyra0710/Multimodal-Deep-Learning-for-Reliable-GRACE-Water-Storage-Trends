"""Safe, CPU-only loaders for the checkpoints used by the presentation demo."""
from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))
if str(ROOT / "contributions" / "temporal_transformer") not in sys.path:
    sys.path.insert(0, str(ROOT / "contributions" / "temporal_transformer"))


@dataclass(frozen=True)
class ModelStatus:
    available: bool
    message: str


LSTM_VARIANTS = {
    "GRACE-only ensemble": ("lstm", "lstm", "lstm_model_spec.json"),
    "Aligned GRACE-only ensemble": ("lstm_aligned_grace", "lstm_aligned_grace", "lstm_aligned_grace_model_spec.json"),
    "Aligned multimodal ensemble": ("lstm_aligned_combined", "lstm_aligned_combined", "lstm_aligned_combined_model_spec.json"),
}
TRANSFORMER_VARIANTS = {"GRACE-only": "grace", "Multimodal": "combined"}
CONVLSTM_VARIANTS = {
    "GRACE-only": "grace_only_best.pt",
    "Multimodal": "multimodal_best.pt",
    "Geographic holdout multimodal (NW India)": "geographic_holdout_multimodal_best.pt",
}
TCN_VARIANTS = {
    "GRACE-only": "tcn_tws.json",
    "P/T-only": "tcn_precip_t2m.json",
    "Early fusion (GRACE + P/T)": "tcn_tws_precip_t2m.json",
    "Late fusion (GRACE | P/T)": "tcn_late_fusion.json",
}


def checkpoint_status(family: str, variant: str) -> ModelStatus:
    if family == "TCN":
        required = [ROOT / "scripts" / "tcn_forecast.py", ROOT / "configs" / "tcn_config.yaml"]
        if variant == "Late fusion (GRACE | P/T)":
            required += [ROOT / "models" / "tcn_late_fusion.json", ROOT / "models" / "tcn_tws.json",
                         ROOT / "models" / "tcn_tws.pt", ROOT / "models" / "tcn_precip_t2m.json", ROOT / "models" / "tcn_precip_t2m.pt"]
        else:
            spec = ROOT / "models" / TCN_VARIANTS[variant]
            required += [spec, spec.with_suffix(".pt")]
        missing = [str(p.relative_to(ROOT)) for p in required if not p.exists()]
        return ModelStatus(not missing, "Ready" if not missing else f"Missing: {', '.join(missing)}")
    if family == "LSTM":
        folder, prefix, spec = LSTM_VARIANTS[variant]
        members = [ROOT / "models" / folder / f"{prefix}_member_seed{i}.pt" for i in range(5)]
        missing = [p.name for p in members + [ROOT / "models" / folder / spec] if not p.exists()]
        return ModelStatus(not missing, "Ready" if not missing else f"Missing: {', '.join(missing)}")
    if family == "Transformer":
        name = TRANSFORMER_VARIANTS[variant]
        p = ROOT / "contributions" / "temporal_transformer" / "results" / name
        missing = [x.name for x in (p / "model.pt", p / "run.json") if not x.exists()]
        return ModelStatus(not missing, "Ready" if not missing else f"Missing: {', '.join(missing)}")
    if family == "ConvLSTM":
        p = ROOT / "models" / "convlstm" / CONVLSTM_VARIANTS[variant]
        return ModelStatus(p.exists(), "Ready" if p.exists() else f"Missing: {p}")
    return ModelStatus(False, "Unknown model family")


def _torch():
    import torch
    return torch


def _trusted_load(path: Path):
    """Load local project checkpoints without executing arbitrary pickle code."""
    return _torch().load(path, map_location="cpu", weights_only=True)


def load_lstm(variant: str):
    """Return eval-mode ensemble and original saved configuration."""
    from lstm_forecast import build_model
    folder, prefix, spec_name = LSTM_VARIANTS[variant]
    base = ROOT / "models" / folder
    spec = json.loads((base / spec_name).read_text())
    models = []
    for seed in spec["config"]["training"]["seeds"]:
        model = build_model(spec["config"])
        state = _trusted_load(base / f"{prefix}_member_seed{seed}.pt")
        if not isinstance(state, dict) or not state:
            raise ValueError(f"Invalid LSTM state dictionary for seed {seed}")
        model.load_state_dict(state, strict=True)
        model.eval()
        models.append(model)
    return models, spec


def load_transformer(variant: str):
    from train import TemporalTransformer
    name = TRANSFORMER_VARIANTS[variant]
    base = ROOT / "contributions" / "temporal_transformer" / "results" / name
    run = json.loads((base / "run.json").read_text())
    model = TemporalTransformer(len(run["variables"]) + len(run["calendar"]))
    model.load_state_dict(_trusted_load(base / "model.pt"), strict=True)
    model.eval()
    return model, run


def load_convlstm(variant: str):
    from convlstm import ConvLSTMForecaster
    path = ROOT / "models" / "convlstm" / CONVLSTM_VARIANTS[variant]
    ckpt = _trusted_load(path)
    required = {"model_state", "channels", "config", "normalization"}
    if not isinstance(ckpt, dict) or not required.issubset(ckpt):
        raise ValueError(f"{path.name} is not a compatible ConvLSTM checkpoint")
    channels = ckpt["channels"]
    model = ConvLSTMForecaster(len(channels), hidden_channels=ckpt["config"]["hidden_channels"])
    model.load_state_dict(ckpt["model_state"], strict=True)
    model.eval()
    return model, ckpt


def load_tcn(variant: str):
    """Use the original TCN loader and saved architecture specifications."""
    import tcn_forecast
    if variant == "Late fusion (GRACE | P/T)":
        coefficients = json.loads((ROOT / "models" / "tcn_late_fusion.json").read_text())
        grace = tcn_forecast.load_trained_model(ROOT / "models" / "tcn_tws.json")
        drivers = tcn_forecast.load_trained_model(ROOT / "models" / "tcn_precip_t2m.json")
        return (grace, drivers, coefficients)
    return tcn_forecast.load_trained_model(ROOT / "models" / TCN_VARIANTS[variant])
