# Multimodal Deep Learning for Reliable GRACE Water Storage Trends

DATA 255 Group 5 project.

This project predicts terrestrial water-storage anomalies (TWSA) in centimeters from NASA GRACE/GRACE-FO observations. It evaluates temporal and spatiotemporal models using recent TWSA history and, for multimodal experiments, precipitation and near-surface temperature. The repository also includes a local Streamlit demonstration that loads saved weights and performs CPU inference without retraining.

## Models implemented

| Model | Main input variants | Interactive demo |
|---|---|---|
| LSTM ensemble | GRACE-only; aligned GRACE-only; aligned GRACE + precipitation + temperature | Yes |
| Temporal Convolutional Network (TCN) | GRACE-only; precipitation/temperature-only; early fusion; late fusion | Yes |
| Temporal Transformer | GRACE-only; GRACE + precipitation + temperature | Yes |
| ConvLSTM | GRACE-only; multimodal; geographic-holdout multimodal | Yes |
| Ridge regression and persistence baselines | TWSA history and/or precipitation/temperature baseline features | Recorded-results comparison only |

LSTM, Transformer, and ConvLSTM variants in the demo are one-month-ahead forecasts. TCN weather-enabled variants use target-month precipitation and temperature, so they are labeled as **nowcasts** and should not be compared directly with strict forecasts.

## Datasets

- **GRACE/GRACE-FO:** JPL liquid-water-equivalent thickness anomalies, used as TWSA targets.
- **GPM IMERG:** monthly precipitation.
- **MERRA-2:** monthly mean 2 m air temperature.

The shared multimodal input is `p_t_tws_aligned_0.5deg_final.nc`, which contains aligned `tws`, `precip`, `t2m`, masks, and coordinates. Download it from [Google Drive](https://drive.google.com/file/d/1PtI-xZWbaLKjYlG1mjAVoOs-Syh3WrR4/view?usp=sharing) if it is not already local. Large datasets are kept outside GitHub; the demo expects this file at:

```text
data/external/p_t_tws_aligned_0.5deg_final.nc
```

## Running the demo

The demo uses saved checkpoints and genuine prepared test inputs. It does **not** train or fine-tune models, and it runs on CPU.

1. Clone the repository and move into it.

   ```bash
   git clone https://github.com/Lyra0710/Multimodal-Deep-Learning-for-Reliable-GRACE-Water-Storage-Trends.git
   cd Multimodal-Deep-Learning-for-Reliable-GRACE-Water-Storage-Trends
   ```

2. Create a virtual environment and install demo dependencies. Jupyter is needed only for one-time preparation.

   ```bash
   python -m venv .venv
   source .venv/bin/activate
   python -m pip install --upgrade pip
   python -m pip install -r demo/requirements.txt jupyter
   ```

3. Ensure the aligned NetCDF file is available at `data/external/p_t_tws_aligned_0.5deg_final.nc`. The preparation notebook checks this path first and, when absent, attempts the documented Google Drive download with `gdown`. If Drive access is restricted, download the file manually from the link above and place it at that path.

4. Run the preparation notebook once from the repository root:

   ```bash
   jupyter notebook notebooks/Prepare_Demo_Data.ipynb
   ```

   Run its cells in order. It validates the dataset structure and recorded SHA-256, then creates compact local inputs in `demo/artifacts/`. These artifacts preserve the saved-model input conventions, masks, coordinates, history windows, and training-derived normalization needed by the demo. They are not committed to Git.

5. Start Streamlit:

   ```bash
   python -m streamlit run demo/app.py
   ```

6. Open the local URL printed by Streamlit, usually `http://localhost:8501`.

The **Live Demo** tab generates observed-versus-predicted point time series or ConvLSTM maps for a selected region and test month. The **Model Comparison** tab shows recorded final-summary metrics while keeping forecast, nowcast, and differing evaluation windows separate.

## Saved model checkpoints

| Model family | Saved checkpoint or specification | Notes |
|---|---|---|
| LSTM | `models/lstm/`, `models/lstm_aligned_grace/`, `models/lstm_aligned_combined/` | Five-member ensembles; each folder includes a model specification JSON. |
| TCN | `models/tcn_tws.pt`, `models/tcn_precip_t2m.pt`, `models/tcn_tws_precip_t2m.pt` with matching JSON files | Loaded through the original [`scripts/tcn_forecast.py`](scripts/tcn_forecast.py) implementation; late-fusion coefficients are in `models/tcn_late_fusion.json`. |
| Temporal Transformer | `contributions/temporal_transformer/results/grace/model.pt`, `contributions/temporal_transformer/results/combined/model.pt` | Run metadata and saved scaling are in each adjacent `run.json`. |
| ConvLSTM | `models/convlstm/grace_only_best.pt`, `models/convlstm/multimodal_best.pt`, `models/convlstm/geographic_holdout_multimodal_best.pt` | Geographic-holdout inference is limited to the saved Northwest India holdout setup. |
| Baselines | `models/grace_fo_one_month_persistence_baseline.json`, `models/p_t_tws_baselines.json` | Baselines are shown through recorded results, not live demo inference. |

If a checkpoint is absent from a clone, do not substitute a randomly initialized model. Restore the corresponding tracked model file from the repository or obtain the project artifact from the team before using that variant.

## Repository structure

```text
configs/       Model, split, and data configuration files
data/          Local processed data and externally stored large datasets
demo/          Streamlit app, saved-model loaders, and local artifact preparation helpers
models/        Saved model checkpoints and specifications
notebooks/     Preparation and analysis notebooks
scripts/       Original preprocessing, training, evaluation, and model implementations
results/       Saved metrics, figures, and prediction outputs
```

## Results

Recorded evaluation files report mean absolute error (MAE), root mean squared error (RMSE), and Pearson correlation where applicable. Key final-summary sources include:

- [LSTM metrics](results/metrics/lstm_test_metrics.csv) and aligned [GRACE-only](results/metrics/lstm_aligned_grace_test_metrics.csv) / [multimodal](results/metrics/lstm_aligned_combined_test_metrics.csv) metrics.
- [TCN test metrics](results/metrics/tcn_test_metrics.csv).
- [Transformer comparison metrics](contributions/temporal_transformer/results/metrics.csv).
- [ConvLSTM metrics](results/metrics/ConvLSTM/test_metrics.csv) and [geographic-holdout metrics](results/metrics/ConvLSTM/geographic_holdout_metrics.csv).
- [Ridge metrics](contributions/combined_dataset_analysis_ridge/test_metrics.csv) and [persistence metrics](results/metrics/grace_fo_persistence_metrics.json).

Evaluation dates, geographic masks, valid cells, RMSE aggregation, and forecast-versus-nowcast timing vary across workflows. Metrics should be compared only when those conditions match.

## Reproducibility

- The interactive demo uses existing saved weights and does not perform training.
- Preserve the original preprocessing, chronological splits, masks, channel order, and normalization when reproducing an experiment.
- The prepared demo supports CPU inference; GPU and Colab are not required for the presentation workflow.
- Training and analysis notebooks remain separate from the Streamlit demo.

## References

- [JPL GRACE/GRACE-FO Mascon CRI RL06.3Mv04](https://podaac.jpl.nasa.gov/dataset/TELLUS_GRAC-GRFO_MASCON_CRI_GRID_RL06.3_V4)
- [GPM IMERG at NASA GES DISC](https://disc.gsfc.nasa.gov/datasets?keywords=GPM_3IMERGM_07)
- [MERRA-2 at NASA GES DISC](https://disc.gsfc.nasa.gov/datasets?keywords=M2TMNXSLV_5.12.4)
- [Project repository](https://github.com/Lyra0710/Multimodal-Deep-Learning-for-Reliable-GRACE-Water-Storage-Trends)
