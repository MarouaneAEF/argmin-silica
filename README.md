# argmin-silica

**A reproducible ML pipeline that predicts silica impurity in a mining flotation concentrate.**
Data, models and metrics are versioned with [DVC](https://dvc.org), stored on [DagsHub](https://dagshub.com/MarouaneAEF/argmin-silica), and rebuilt end-to-end with a single command.

---

## Why

In iron-ore froth flotation, the **silica content of the concentrate** is the main quality indicator, but it is measured in a laboratory, hours after the fact. Predicting it from process sensors (air flow, froth level, reagent flows, pulp pH and density) gives operators an early signal and lets them adjust the process before off-spec material is produced.

The engineering goal of this project goes beyond the model itself: **any result must be reproducible**. The same data, code and parameters always rebuild the same model and the same scores, and every change is traceable.

## Data

| | |
|---|---|
| Source | hourly averages from a flotation plant, April to September 2017 |
| Rows | 1,817 |
| Features | 8 process variables: `ave_flot_air_flow`, `ave_flot_level`, `iron_feed`, `starch_flow`, `amina_flow`, `ore_pulp_flow`, `ore_pulp_pH`, `ore_pulp_density` |
| Target | `silica_concentrate` (%), mean 2.16, std 1.05, range 0.85 to 5.33 |

The raw file is tracked by DVC (`data/raw_data/raw.csv.dvc`). It is not stored in Git.

## Pipeline

Five stages, declared in [`dvc.yaml`](dvc.yaml). Each stage is a standalone script, and stages are linked only through the files they read and write:

```mermaid
flowchart TD
    raw[(raw.csv)] --> split
    params[/params.yaml/] --> split
    params --> grid
    split -->|X_train, X_test| normalize
    split -->|y_train| grid
    split -->|y_train| train
    split -->|y_test| eval
    normalize -->|X_train_scaled| grid
    normalize -->|X_train_scaled| train
    normalize -->|X_test_scaled| eval
    grid -->|best_params.pkl| train
    train -->|gbr_model.pkl| eval
    eval --> pred[(predictions.csv)]
    eval --> scores[/scores.json/]
```

| Stage | Script | Output |
|---|---|---|
| `split` | `src/data/split_data.py` | train/test sets (80/20, seeded) |
| `normalize` | `src/data/normalize_data.py` | standardized features (`StandardScaler` fitted on the training set only) |
| `grid` | `src/models/grid_search.py` | `models/best_params.pkl` (5-fold `GridSearchCV`, R² scoring) |
| `train` | `src/models/training.py` | `models/gbr_model.pkl` (`GradientBoostingRegressor`) |
| `eval` | `src/models/evaluate.py` | `data/predictions.csv`, `metrics/scores.json` |

All tunable values (split ratio, seed, hyperparameter grid) live in [`params.yaml`](params.yaml). DVC tracks them, so changing one of them re-runs only the stages that depend on it.

## Results

| Metric | Test set |
|---|---|
| R² | 0.232 |
| MSE | 0.769 (RMSE ≈ 0.88 % silica) |

Best hyperparameters: `n_estimators=300`, `learning_rate=0.01`, `max_depth=5`.

## Reproduce

```bash
git clone https://github.com/MarouaneAEF/argmin-silica.git
cd argmin-silica
python -m venv env && source env/bin/activate
pip install -r requirements.txt

dvc pull        # fetch data and models from DagsHub
dvc repro       # rebuild whatever is out of date (nothing, if the files are unchanged)
dvc metrics show
```

To run an experiment, edit `params.yaml`, then run `dvc repro`, and compare with `dvc metrics diff`.

## Repository layout

```
├── data/
│   ├── raw_data/          raw.csv (DVC)
│   ├── processed_data/    train/test splits and scaled features (DVC)
│   └── predictions.csv    (DVC)
├── models/                best_params.pkl, gbr_model.pkl (DVC)
├── metrics/scores.json    (Git)
├── src/
│   ├── data/              split_data.py, normalize_data.py
│   └── models/            grid_search.py, training.py, evaluate.py
├── params.yaml
├── dvc.yaml / dvc.lock
└── requirements.txt
```

## Limitations and next steps

- **Random split on a time series.** Hourly measurements are autocorrelated, so a shuffled split leaks information between train and test. A chronological split (or `TimeSeriesSplit`) would give a more honest estimate.
- **Modest R² (0.23).** The 8 instantaneous features explain only part of the variance. Lagged features and rolling statistics, which capture process dynamics, are the natural next step.
- **Experiment tracking.** Adding MLflow or DVC experiments would make it easier to compare runs.

## Stack

Python 3.12 · pandas · scikit-learn · DVC (S3 remote on DagsHub) · Git / GitHub

---

*Initial project structure from the DataScientest MLOps program.*
