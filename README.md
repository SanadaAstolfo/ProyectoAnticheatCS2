# CS2 Anti-Cheat Demo Analyzer

A Deep Learning research prototype (**CS2 Anticheat Overwatch**) for inspecting Counter-Strike 2 demo files (`.dem`). It combines a desktop scoreboard and telemetry parser (`demoparser2`) with a hybrid **CNN-GRU** model (TensorFlow/Keras) that assigns suspicion scores to players based on kill-centered behavioral telemetry windows.

> **Disclaimer:** Model outputs are intended solely to support manual review. A suspicion score is not proof of cheating and must not be treated as an automatic ban decision.

## Architecture & Approach

- **Hybrid CNN-GRU Architecture:** Processes input tensors of shape `(256, 37)` using two 1D convolutional blocks (128 and 64 filters with `MaxPooling1D`) to extract local movement patterns, followed by two stacked GRU layers (100 and 50 units with `Dropout`) and a Sigmoid output layer to model temporal dependencies and output a per-kill suspicion probability.
- **Kill-Focused Windowing:** Parses match telemetry to locate `player_death` events and extracts asymmetric context windows of **256 ticks** (~4 seconds at 64 ticks/s: **224 ticks pre-kill** and **32 ticks post-kill**), narrowing evaluation to high-signal combat segments rather than scoring every tick of a full match.
- **Dual-Threshold Alerting:** Flags players for manual review when either their average kill probability exceeds the calibrated threshold or an isolated high-risk spike occurs: `(\bar{p}_{kills} > 0.38) OR (p_{max} > 0.50)`.
- **Local, Non-Invasive Analysis:** Demo parsing and model inference run locally on `.dem` replay files without requiring kernel-level access. Optional external player-profile links (Steam, CSStats, Leetify) require an internet connection if used.

## Features

- Select a local folder of CS2 `.dem` files and load a match in the desktop app.
- Display match metadata, team scores, and player statistics.
- Run local model inference over 256-tick telemetry windows extracted around detected kills.
- Display per-player suspicion scores and highlight players meeting the dual-threshold criterion (`mean > 0.38` or `max > 0.50`) for manual review.
- Explore, filter, and train models using the included Jupyter notebooks and CLI scripts.

## Evaluation Results

Evaluated on an independent holdout split (`X_test`) of **302 kill-focused sequences** (237 legitimate, 65 cheaters):

- **ROC-AUC:** `0.85`
- **Average Precision (PR-AUC):** `0.67`
- **Model Footprint:** `129,523` parameters · `1.53 MB` on disk · `426.33 MB` RAM · `57.67 ms (±1.42)` per kill (sequential CPU inference)

| Cheater Class Metric | Standard Threshold (`0.80`) | Optimal Threshold (`0.38`) |
| :--- | :---: | :---: |
| **Recall** | 0.43 | **0.63** |
| **Precision** | 0.68 | 0.53 |
| **F1-Score** | 0.53 | **0.57** |

| ROC Curve | Precision-Recall Curve |
| :---: | :---: |
| ![ROC Curve](results/curva_roc_final.png) | ![Precision-Recall Curve](results/curva_precision_recall_final.png) |

## Repository Layout

```text
AnticheatDEM/
  app_anticheat.py                   # Desktop GUI & local inference runner
  anticheat_model_kill_focused.keras # Trained CNN-GRU model
  columnas_numericas.pkl             # Expected numerical feature schema
  scaler_entrenado.pkl               # Fitted feature scaler
notebooks/                           # EDA, dataset filtering, and experimentation
results/                             # Evaluation plots (ROC, Precision-Recall)
src/                                 # CLI training scripts
requirements.txt
```

## Requirements

- **Python 3.12** (current development environment; prototype validated on Python 3.10+).
- **Windows** is recommended for the desktop GUI (built with Tkinter and CustomTkinter).
- Core stack: `TensorFlow/Keras`, `NumPy`, `Pandas`, `scikit-learn`, `demoparser2`, `CustomTkinter`.

Install dependencies from the repository root:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run the Desktop Application

From the repository root:

```powershell
python AnticheatDEM\app_anticheat.py
```

Choose a local folder containing `.dem` files, select a demo to inspect match metadata and the scoreboard, and trigger model inference via the analysis button. Players exceeding `mean > 0.38` or `max > 0.50` are highlighted in red for manual inspection.

The app loads the following artifacts from `AnticheatDEM/`:

- `anticheat_model_kill_focused.keras`
- `scaler_entrenado.pkl`
- `columnas_numericas.pkl`

If the model file is unavailable, the application still parses match metadata and scoreboards without AI scoring.

## Reproducible Training

The training scripts expect `subset_cs2cd.csv` (~8.8 GB, derived from the [CS2CD dataset](https://doi.org/10.57967/hf/5654) by Loo & Lužkov, 2025) in the repository root. Due to file size constraints, the dataset is excluded via `.gitignore` and can be prepared using `notebooks/FiltradoCS2cd.ipynb`.

Run commands from the repository root:

```powershell
python src\modeloCS2umbral.py   # Samples up to 2M legitimate and 1M cheating rows (kill-focused)
python src\modeloCS2Kills.py    # Trains the kill-focused model on the full dataset
python src\modeloCS2.py         # Trains the baseline sequence model on the full dataset
```

Training scripts write newly generated model and evaluation artifacts to the current working directory. To use updated kill-focused artifacts in the desktop app, place the `.keras` model, scaler, and feature-column files into `AnticheatDEM/` using the expected filenames above.

## Notebooks

Open the notebooks under `notebooks/` in VS Code or Jupyter (`ipykernel` is included in `requirements.txt`):

- `EDAcs2cd.ipynb` and `EDAsoftCS2.ipynb`: exploratory data analysis.
- `FiltradoCS2cd.ipynb`: CS2CD dataset loading (via `datasets`) and filtering.
- `ModeloCS2CD.ipynb`: architecture and hyperparameter experimentation.

## Limitations & Roadmap

- **Current Limitation:** Because the CNN-GRU model relies on input/mouse telemetry (`usercmd_mouse_dx/dy`), it targets active mechanical cheats (e.g., aimbots) and is structurally blind to passive visual cheats (Wallhack/ESP) that do not alter physical aiming behavior.
- **Planned Updates (v2):**
  - Full-dataset streaming training pipeline for the CNN-GRU model to push mechanical cheat detection above 90%.
  - 3D spatial scene reconstruction and occlusion modeling via a Spatio-Temporal GNN to detect Wallhack/ESP behavior.
  - C++ / ONNX Runtime inference migration for lower-latency auditing.

## Reference

If you use this code or prototype in your research, please cite:

> A. Matus, P. Schwarzenberg, P. Quinsacara and B. Peralta, "A Deep Learning Approach to Cheat Detection in Counter-Strike 2," *2026 LII Latin American Computer Conference (CLEI)*, Mexico D.F., Mexico, 2026, pp. 1–8, doi: `10.1109/CLEI71791.2026.11808830`.

```bibtex
@INPROCEEDINGS{11808830,
  author={Matus, Alejandro and Schwarzenberg, Pablo and Quinsacara, Paulo and Peralta, Billy},
  booktitle={2026 LII Latin American Computer Conference (CLEI)}, 
  title={A Deep Learning Approach to Cheat Detection in Counter-Strike 2}, 
  year={2026},
  volume={},
  number={},
  pages={1-8},
  keywords={Modeling;Signal detection;Convolutional neural networks;Printing;Windows;Mice;Training;Games;Measurement;Architecture;Aimbot;Anti-Cheat;Anomaly Detection;CNN;Counter-Strike 2;Deep Learning;Game Safety;GRU;Machine Learning;Spinbot;Triggerbot;Wallhack},
  doi={10.1109/CLEI71791.2026.11808830}}
```

## Notes

- Demo parsing and inference run locally; results depend on training data, model weights, demo integrity, and available tick telemetry.
- Inference requires strict alignment between the `.keras` model, `scaler_entrenado.pkl`, and `columnas_numericas.pkl`.
