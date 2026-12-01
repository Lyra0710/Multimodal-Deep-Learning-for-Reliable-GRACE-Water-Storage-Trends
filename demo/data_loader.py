"""Create and read compact, local inputs for the saved-model demonstration.

Preparation is deliberately separate from Streamlit: it reads the full NetCDF once, while the
presentation only reads ``demo/artifacts/demo_inputs.npz``.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "demo" / "artifacts"
ARCHIVE = ARTIFACTS / "demo_inputs.npz"
METADATA = ARTIFACTS / "metadata.json"
EXPECTED_SHA256 = "b361f2066e8d7aee1cb1d6ae5fa640c75e44be4a2efe4a28d5652dbf28060e83"
REGIONS = {"Central Valley, California": (37.5, -120.5), "Northwest India": (29.0, 75.0),
           "Central Amazon": (-5.0, -62.5), "Tigris–Euphrates": (34.0, 43.0)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def aligned_path() -> Path:
    external = ROOT / "data" / "external" / "p_t_tws_aligned_0.5deg_final.nc"
    return external if external.exists() else ROOT / "data" / "processed" / "p_t_tws_aligned_0.5deg_final.nc"


def artifact_status() -> tuple[bool, str]:
    if not ARCHIVE.exists() or not METADATA.exists():
        return False, "Demo inputs have not been prepared. Run notebooks/Prepare_Demo_Data.ipynb."
    return True, "Ready"


def _require_xarray():
    import xarray as xr
    return xr


def _months(ds):
    return pd.DatetimeIndex(ds.time.values).to_period("M")


def _nearest_valid(mask, lat, lon, wanted_lat, wanted_lon):
    lon_delta = np.abs(((lon - wanted_lon + 180) % 360) - 180)
    distance = (lat[:, None] - wanted_lat) ** 2 + lon_delta[None, :] ** 2
    distance = np.where(mask, distance, np.inf)
    row, col = np.unravel_index(np.argmin(distance), distance.shape)
    if not np.isfinite(distance[row, col]):
        raise ValueError("No valid cell for requested region")
    return int(row), int(col)


def _load_split_cells(regions):
    """Original LSTM source, retaining training inputs and exact selected-cell static feature."""
    import sys
    sys.path.insert(0, str(ROOT / "scripts"))
    from lstm_forecast import read_split
    target, mask_name = "lwe_thickness", "land_mask"
    files = [ROOT / "data" / "processed" / f"grace_fo_{p}.nc" for p in ("train", "validation", "test")]
    if not all(p.exists() for p in files):
        raise FileNotFoundError("Missing one or more data/processed/grace_fo_{train,validation,test}.nc files")
    parts = [read_split(p, target, mask_name) for p in files]
    land, lat, lon = parts[0]["land"] == 1, parts[0]["lat"], parts[0]["lon"]
    land &= np.abs(lat)[:, None] <= 60
    tws = np.concatenate([p["tws"] for p in parts])
    months = parts[0]["months"].append([p["months"] for p in parts[1:]])
    train = np.asarray(months.year <= 2022)
    flat = tws[:, land]
    change = np.vstack([np.full((1, flat.shape[1]), np.nan, np.float32), np.diff(flat, axis=0)])
    scales = np.maximum(np.nanstd(change[train], axis=0), .5)
    log = np.log(scales); static_all = (log - log.mean()) / log.std()
    arrays = {"original_month_year": months.year.values, "original_month_month": months.month.values}
    for name, (a, b) in regions.items():
        r, c = _nearest_valid(land, lat, lon, a, b)
        pos = int(np.searchsorted(np.flatnonzero(land.ravel()), np.ravel_multi_index((r, c), land.shape)))
        key = "original_" + _safe(name)
        arrays[key + "_tws"] = tws[:, r, c].astype("float32")
        arrays[key + "_latlon"] = np.array([lat[r], lon[c]], dtype="float32")
        arrays[key + "_static"] = np.array(static_all[pos], dtype="float32")
    return arrays


def _safe(name):
    return "".join(c if c.isalnum() else "_" for c in name).strip("_")


def prepare_artifacts(aligned: Path | None = None) -> dict:
    """Build compact real test examples and training-derived metadata. No fitting occurs."""
    xr = _require_xarray()
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    aligned = aligned or aligned_path()
    if not aligned.exists():
        raise FileNotFoundError(f"Missing aligned dataset: {ROOT / 'data/external/p_t_tws_aligned_0.5deg_final.nc'}")
    digest = sha256(aligned)
    if digest != EXPECTED_SHA256:
        raise ValueError(f"Aligned dataset SHA-256 mismatch: expected {EXPECTED_SHA256}, got {digest}")
    arrays = _load_split_cells(REGIONS)
    with xr.open_dataset(aligned) as ds:
        required = {"tws", "precip", "t2m", "training_mask", "time", "lat", "lon"}
        missing = required - set(ds.variables) - set(ds.coords)
        if missing or ds.tws.attrs.get("units") != "cm":
            raise ValueError(f"Unexpected aligned dataset; missing={sorted(missing)}, tws units={ds.tws.attrs.get('units')}")
        months = _months(ds)
        if (months[0], months[-1]) != (pd.Period("2000-06", "M"), pd.Period("2025-09", "M")):
            raise ValueError("Aligned dataset dates do not match the recorded final artifact")
        sel = months >= pd.Period("2018-01", "M")
        mask = ds.training_mask.values.astype(bool) & (np.abs(ds.lat.values)[:, None] <= 60)
        # LSTM's static feature is normalized across all eligible cells, not per selected point.
        # Calculate it from the original full training grid once, then retain only selected values.
        full_tws = ds.tws.values[sel][:, mask].astype("float32")
        train_rows = (months[sel].year >= 2019) & (months[sel].year <= 2022)
        changes = np.vstack([np.full((1, full_tws.shape[1]), np.nan, np.float32), np.diff(full_tws, axis=0)])
        scales = np.maximum(np.nanstd(changes[train_rows], axis=0), .5)
        log_scales = np.log(scales)
        aligned_static = (log_scales - log_scales.mean()) / log_scales.std()
        arrays["aligned_month_year"], arrays["aligned_month_month"] = months[sel].year.values, months[sel].month.values
        for name, (a, b) in REGIONS.items():
            r, c = _nearest_valid(mask, ds.lat.values, ds.lon.values, a, b)
            key = "aligned_" + _safe(name)
            arrays[key + "_values"] = np.column_stack([ds[v].values[sel, r, c] for v in ("tws", "precip", "t2m")]).astype("float32")
            arrays[key + "_latlon"] = np.array([ds.lat.values[r], ds.lon.values[c]], dtype="float32")
            cell_position = int(np.searchsorted(np.flatnonzero(mask.ravel()), np.ravel_multi_index((r, c), mask.shape)))
            arrays[key + "_static"] = np.array(aligned_static[cell_position], dtype="float32")
        # The TCN uses different nowcast feature construction. Reuse its original
        # explanation_inputs routine once and retain only selected-cell features.
        import sys
        if str(ROOT / "scripts") not in sys.path:
            sys.path.insert(0, str(ROOT / "scripts"))
        import tcn_forecast
        tcn_config = tcn_forecast.load_tcn_config(ROOT / "configs" / "tcn_config.yaml")
        cube = tcn_forecast.alignment.PixelCube.from_dataset(ds)
        for stem in ("tcn_tws", "tcn_precip_t2m", "tcn_tws_precip_t2m"):
            spec_path = ROOT / "models" / f"{stem}.json"
            if not spec_path.exists():
                continue
            _, spec = tcn_forecast.load_trained_model(spec_path)
            features = tcn_forecast.explanation_inputs(cube, spec, tcn_config).features.numpy()[sel]
            for name, (a, b) in REGIONS.items():
                r, c = _nearest_valid(mask, ds.lat.values, ds.lon.values, a, b)
                pixel = int(np.ravel_multi_index((r, c), mask.shape))
                index = int(np.searchsorted(cube.pixels, pixel))
                if index >= len(cube.pixels) or cube.pixels[index] != pixel:
                    raise ValueError(f"TCN mask does not include selected location: {name}")
                arrays[f"{stem}_{_safe(name)}_features"] = features[:, index].astype("float32")
        # Two 32x32 geographic patches: normal models may use either; holdout is NW India only.
        for name in ("Central Valley, California", "Northwest India"):
            a, b = REGIONS[name]; r, c = _nearest_valid(mask, ds.lat.values, ds.lon.values, a, b)
            top = max(0, min(r - 16, len(ds.lat) - 32)); left = max(0, min(c - 16, len(ds.lon) - 32))
            key = "patch_" + _safe(name)
            arrays[key + "_features"] = np.stack([ds[v].values[sel, top:top+32, left:left+32] for v in ("tws", "precip", "t2m")], axis=1).astype("float32")
            arrays[key + "_target"] = ds.tws.values[sel, top:top+32, left:left+32].astype("float32")
            arrays[key + "_valid"] = (mask[top:top+32, left:left+32]).astype(bool)
            arrays[key + "_lat"] = ds.lat.values[top:top+32]; arrays[key + "_lon"] = ds.lon.values[left:left+32]
    np.savez_compressed(ARCHIVE, **arrays)
    meta = {"aligned_path": str(aligned), "aligned_sha256": digest, "regions": list(REGIONS),
            "prepared_from": "original raw observations; no model training or normalization fitting on test observations"}
    METADATA.write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def load_artifacts():
    ok, message = artifact_status()
    if not ok:
        raise FileNotFoundError(message)
    return dict(np.load(ARCHIVE, allow_pickle=False)), json.loads(METADATA.read_text())
