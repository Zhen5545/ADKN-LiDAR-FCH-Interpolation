# ADKN

Implementation of the **ADKN** architecture for spatial interpolation: an
attention-based deep kriging network combined with regression kriging, a
Yeo-Johnson target transform, and TPE-based hyperparameter optimization.

## Repository layout

```
.
├── main.py                 # command-line entry point
├── requirements.txt
├── Data/                   # datasets + preprocessing
│   ├── dataset.py          # DataSet, CovariateHandler, CovariateSelector
│   └── README.md
├── model/                  # network definition + trained weights
│   ├── net.py              # ADKN architecture (ADKN and its sub-modules)
│   └── README.md
├── run/                    # run scripts, launch, and configuration
│   ├── config.py           # all paths, hyperparameters, and options (Config)
│   ├── train.py            # training loop and grid interpolation
│   ├── hyperopt.py         # TPE hyperparameter search (Optuna)
│   └── pipeline.py         # per-parameter processing and the run() driver
├── utils/                  # helper functions
│   └── utils.py            # transforms, trend model, smoothing, metrics, plots
└── results/                # experiment outputs (metrics, rasters, plots, logs)
    └── README.md
```

## Requirements

```bash
pip install -r requirements.txt
```

Tested with Python 3.9+. A CUDA-capable GPU is recommended but not required;
the code falls back to CPU automatically.

## Data

The pipeline expects the following files under `Data/` (these are **not**
included in this repository):

```
Data/
├── train.csv              # training samples
├── test.csv               # test samples
├── covariates/*.tif       # covariate rasters (GeoTIFF)
└── boundary/boundary.shp  # study-area boundary (shapefile, with .shx/.dbf/.prj)
```

`train.csv` and `test.csv` must contain coordinate columns `x` and `y`, one
column per covariate, and one column per target variable. Columns listed in
`Config.EXCLUDE_COLS` are never treated as targets.

## Usage

```bash
python main.py
```

All paths and options live in the `Config` class in `run/config.py`. You can
also drive the pipeline from Python and override individual fields:

```python
from run.config import Config
from run.pipeline import run

Config.TRAIN_CSV = "Data/train.csv"
Config.EPOCHS = 500
Config.HYPEROPT_ENABLED = False
run(Config)
```

### Outputs

Written to `Config.OUTPUT_DIR` (`results/` by default):

- `<param>/<param>_Y.tif` / `_Y.png` — prediction in the original data domain
  (after the Yeo-Johnson inverse transform)
- `<param>/<param>_N.tif` / `_N.png` — prediction in the transformed domain
  (before the inverse transform)
- `<param>/<param>.tif` / `.png` — variables without a Yeo-Johnson transform
- per-variable metrics (`_metrics.txt`), prediction CSVs, and
  feature-importance plots
- `summary.txt` and `overall_performance.png` for the whole run

## Hyperparameter optimization

The TPE search (via [Optuna](https://optuna.org/)) is controlled by the
`HYPEROPT_*` fields and the `HYPEROPT_SEARCH_SPACE` dictionary in `Config`.
When enabled, the optimizer runs first, saves the selected configuration to
`hyperopt_results.json` and `optimal_config.py`, and then applies it to the
full run.

**Search space** (as defined in `Config.HYPEROPT_SEARCH_SPACE`):

| Hyperparameter        | Type        | Range / choices                    |
| --------------------- | ----------- | ---------------------------------- |
| `D_MODEL`             | categorical | {32, 48, 64, 96, 128}              |
| `D_TREND`             | int         | [4, 16], step 2                    |
| `TOP_K`               | int         | [5, 30], step 5                    |
| `PE_WEIGHT`           | float       | [0.1, 0.9], step 0.1               |
| `LEARNING_RATE`       | log-uniform | [1e-5, 1e-3]                       |
| `SOFT_ATTENTION_TEMP` | float       | [0.05, 0.3], step 0.05             |

The final configuration used in the paper is the default in `Config`.
Re-running the search writes the selected values to `optimal_config.py`,
ready to paste back into `Config`.

## Citation

If you use this code, please cite:

```
Citation will be added upon publication.
```

## License

Released under the MIT License. See [LICENSE](LICENSE).
