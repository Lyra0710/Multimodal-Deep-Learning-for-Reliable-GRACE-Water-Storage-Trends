"""Minimal saved-model classroom demo; predictions run locally on CPU at click time."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "demo"))
from data_loader import REGIONS, artifact_status, load_artifacts
from inference import convlstm_predict, lstm_predict, tcn_predict, transformer_predict
from model_loader import (CONVLSTM_VARIANTS, LSTM_VARIANTS, TCN_VARIANTS, TRANSFORMER_VARIANTS,
                          checkpoint_status, load_convlstm, load_lstm, load_tcn, load_transformer)

st.set_page_config(page_title="GRACE Water Storage Prediction", layout="wide")
@st.cache_resource(show_spinner=False)
def artifacts(): return load_artifacts()
@st.cache_resource(show_spinner=False)
def cached_lstm(v): return load_lstm(v)
@st.cache_resource(show_spinner=False)
def cached_transformer(v): return load_transformer(v)
@st.cache_resource(show_spinner=False)
def cached_convlstm(v): return load_convlstm(v)
@st.cache_resource(show_spinner=False)
def cached_tcn(v): return load_tcn(v)

VARIANTS = {"LSTM": LSTM_VARIANTS, "TCN": TCN_VARIANTS, "Transformer": TRANSFORMER_VARIANTS, "ConvLSTM": CONVLSTM_VARIANTS}
def key(s): return "".join(c if c.isalnum() else "_" for c in s).strip("_")
def index_for(d, prefix, period):
    year, month = map(int, period.split("-")); hit = np.flatnonzero((d[prefix+"_month_year"] == year) & (d[prefix+"_month_month"] == month))
    if len(hit) != 1: raise ValueError(f"{period} is unavailable in prepared {prefix} inputs")
    return int(hit[0])

def point_prediction(family, variant, region, d, ti):
    suffix = key(region)
    if family == "LSTM":
        prefix = "original" if variant == "GRACE-only ensemble" else "aligned"; base = f"{prefix}_{suffix}"
        values = d[base+"_tws"] if prefix == "original" else d[base+"_values"][:, 0]
        extra = d[base+"_values"][:, 1:] if variant == "Aligned multimodal ensemble" else None
        models, _ = cached_lstm(variant)
        out = lstm_predict(models, values, extra, d[prefix+"_month_month"], ti, d[prefix+"_month_year"] <= 2022, float(d[base+"_static"]))
        return out["prediction_cm"], float(values[ti]), "Forecast"
    base = "aligned_" + suffix; actual = float(d[base+"_values"][ti, 0])
    if family == "Transformer":
        model, run = cached_transformer(variant)
        return transformer_predict(model, run, d[base+"_values"][:, :len(run["variables"])], d["aligned_month_month"], ti), actual, "Forecast"
    if family == "TCN":
        def branch(stem, loaded):
            model, spec = loaded
            return tcn_predict(model, spec, d[f"{stem}_{suffix}_features"][ti-11:ti+1])
        if variant == "Late fusion (GRACE | P/T)":
            grace, weather, coef = cached_tcn(variant); a, b = branch("tcn_tws", grace), branch("tcn_precip_t2m", weather)
            pred = coef["intercept_cm"] + coef["weight[TCN (GRACE only)]"] * a + coef["weight[TCN (P,T only)]"] * b
        else:
            pred = branch(TCN_VARIANTS[variant].removesuffix(".json"), cached_tcn(variant))
        return pred, actual, "Nowcast (target-month weather when applicable)"
    raise ValueError("Point predictions are not used for ConvLSTM")

def maps(actual, prediction, error, lon, lat, limit):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15, 4), constrained_layout=True); fig.patch.set_facecolor("#FFFFFF")
    for axis, values, title in zip(axes, [actual, prediction, error], ["Observed TWSA", "Prediction", "Error (prediction − observed)"]):
        axis.set_facecolor("#FFFFFF"); im = axis.pcolormesh(lon, lat, values, cmap="RdBu_r", vmin=-limit, vmax=limit)
        axis.set(title=title, xlabel="Longitude", ylabel="Latitude"); fig.colorbar(im, ax=axis, label="cm")
    return fig

def live_demo():
    st.header("Live Demo")
    st.caption("Saved checkpoints generate a real local CPU prediction. No training or archived predictions are used.")
    ready, message = artifact_status()
    if not ready: st.error(message); st.code("jupyter notebook notebooks/Prepare_Demo_Data.ipynb"); return
    d, _ = artifacts()
    with st.container(border=True):
        c1,c2,c3,c4,c5 = st.columns([1, 1.45, 1.2, 1, .8])
        family = c1.selectbox("Model", list(VARIANTS)); variant = c2.selectbox("Variant", list(VARIANTS[family]))
        region = c3.selectbox("Region", ["Northwest India"] if variant.startswith("Geographic holdout") else list(REGIONS))
        period = c4.selectbox("Test month", pd.period_range("2024-01", "2025-09", freq="M").astype(str).tolist(), index=12)
        run = c5.button("Run prediction", type="primary", use_container_width=True)
    status = checkpoint_status(family, variant)
    if not status.available: st.warning(status.message); return
    if not run: return
    try:
        if family == "ConvLSTM":
            base = "patch_" + key(region); ti = index_for(d, "aligned", period); model, ckpt = cached_convlstm(variant)
            pred = convlstm_predict(model, ckpt, d[base+"_features"][ti-12:ti]); actual = d[base+"_target"][ti]; valid = d[base+"_valid"] & np.isfinite(actual); error = pred - actual
            a,b,c = st.columns(3); a.metric("Patch MAE", f"{np.abs(error[valid]).mean():.2f} cm"); b.metric("Patch RMSE", f"{np.sqrt(np.mean(error[valid]**2)):.2f} cm"); c.metric("Valid cells", f"{valid.sum():,}")
            limit = float(np.nanpercentile(np.abs(np.r_[actual[valid], pred[valid]]), 98)); st.pyplot(maps(actual, pred, error, d[base+"_lon"], d[base+"_lat"], limit), width="stretch"); return
        prefix = "original" if family == "LSTM" and variant == "GRACE-only ensemble" else "aligned"
        months = pd.period_range("2024-01", "2025-09", freq="M").astype(str).tolist(); rows = []
        for month in months:
            p, actual, timing = point_prediction(family, variant, region, d, index_for(d, prefix, month)); rows.append((month, actual, p, p-actual))
        frame = pd.DataFrame(rows, columns=["Month", "Observed TWSA (cm)", "Prediction (cm)", "Error (cm)"]); current = frame.iloc[months.index(period)]
        a,b,c,e = st.columns(4); a.metric("Prediction", f"{current['Prediction (cm)']:.2f} cm"); b.metric("Observed", f"{current['Observed TWSA (cm)']:.2f} cm"); c.metric("Selected-month error", f"{current['Error (cm)']:.2f} cm"); e.metric("Location RMSE", f"{np.sqrt(np.mean(frame['Error (cm)']**2)):.2f} cm")
        st.caption(f"{timing}. The chart and MAE/RMSE cover this location across Jan 2024–Sep 2025.")
        st.line_chart(frame.set_index("Month")[["Observed TWSA (cm)", "Prediction (cm)"]], width="stretch", height=250)
        st.write(f"**MAE:** {np.mean(np.abs(frame['Error (cm)'])):.2f} cm  ·  **RMSE:** {np.sqrt(np.mean(frame['Error (cm)']**2)):.2f} cm")
    except Exception as exc: st.error(f"Inference was not run: {exc}")

def row(model, variant, mae, rmse, corr, evaluation, coverage, timing, group):
    return {"Model":model,"Variant":variant,"MAE (cm)":mae,"RMSE (cm)":rmse,"Pearson r":corr,"Evaluation":evaluation,"Coverage":coverage,"Timing":timing,"Group":group}

def recorded_summary():
    """Only final-summary files: no member, yearly, grid-search, or raw-metric aggregation."""
    rows=[]
    for filename, label, period in [("lstm_test_metrics.csv","GRACE-only ensemble","2024-01–2025-12"),("lstm_aligned_grace_test_metrics.csv","Aligned GRACE-only ensemble","2024-01–2025-09"),("lstm_aligned_combined_test_metrics.csv","Aligned multimodal ensemble","2024-01–2025-09")]:
        q=pd.read_csv(ROOT/"results"/"metrics"/filename).query("model == 'LSTM (ensemble mean)'").iloc[0]; rows.append(row("LSTM",label,q.mae_cm,q.rmse_cm,q.pearson_r,period,f"{int(q.cells):,} cells","Forecast","Aligned shared" if "aligned" in filename else "GRACE-only"))
    x=pd.read_csv(ROOT/"contributions"/"temporal_transformer"/"results"/"metrics.csv")
    for name,label in [("grace_transformer","GRACE-only"),("combined_transformer","Multimodal")]:
        q=x[x.model==name].iloc[0]; rows.append(row("Transformer",label,q.mae_cm,q.area_weighted_mean_cell_rmse_cm,q.area_weighted_mean_temporal_pearson_r,"2024-01–2025-09",f"{int(q.evaluated_land_cells):,} cells","Forecast","Aligned shared"))
    x=pd.read_csv(ROOT/"results"/"metrics"/"ConvLSTM"/"test_metrics.csv",index_col=0)
    for name,label in [("grace_only","GRACE-only"),("multimodal","Multimodal")]:
        q=x.loc[name]; rows.append(row("ConvLSTM",label,q.MAE_cm,q.RMSE_cm,q.Pearson_r_area_weighted,"2024-01–2025-09",f"{int(q.evaluated_cells):,} cells","Forecast","Aligned shared"))
    x=pd.read_csv(ROOT/"results"/"metrics"/"tcn_test_metrics.csv",index_col=0)
    for name,label in [("TCN (GRACE only)","GRACE-only"),("TCN (P,T only)","P/T-only"),("TCN early fusion (GRACE + P,T)","Early fusion"),("TCN late fusion (GRACE | P,T)","Late fusion")]:
        q=x.loc[name]; rows.append(row("TCN",label,q.MAE_cm,q.RMSE_cm,q.r_area_wtd,"Recorded TCN test window",f"{int(q.n_cells):,} cells","Nowcast","TCN nowcast"))
    return pd.DataFrame(rows)

def comparison():
    st.header("Model Comparison")
    summary=recorded_summary(); group=st.selectbox("Comparison set",summary.Group.unique(),help="Rows are grouped by compatible timing and evaluation setup."); visible=summary[summary.Group==group]
    measure=st.radio("Metric",["RMSE (cm)","MAE (cm)"],horizontal=True); chart=visible.assign(Label=visible.Model+" — "+visible.Variant).set_index("Label")[measure]
    st.bar_chart(chart,width="stretch",height=260)
    st.dataframe(visible.drop(columns="Group"),hide_index=True,width="stretch",column_config={"MAE (cm)":st.column_config.NumberColumn(format="%.3f"),"RMSE (cm)":st.column_config.NumberColumn(format="%.3f"),"Pearson r":st.column_config.NumberColumn(format="%.3f")})
    st.caption("Aligned shared rows use the recorded 21-month aligned workflow. TCN uses target-month weather nowcasting and is separated from forecast rows. The original GRACE-only LSTM has a 24-month test period and is also separate.")

st.title("GRACE Water Storage Prediction")
st.caption("Saved-model inference demo for terrestrial water-storage anomalies (TWSA).")
live, compare = st.tabs(["Live Demo", "Model Comparison"])
with live: live_demo()
with compare: comparison()
