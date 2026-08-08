"""Configuration for the ADKN spatial interpolation pipeline.

All paths, model hyperparameters, and pipeline options live in the
``Config`` class below. Edit them to point at your own data and output
directory, or override individual fields from a script:

    from adkn.config import Config
    Config.TRAIN_CSV = "my_data/train.csv"
    Config.EPOCHS = 500

The optional TPE hyperparameter search (see ``HYPEROPT_*`` fields) reads
``HYPEROPT_SEARCH_SPACE`` and, when enabled, overwrites the model fields
(``D_MODEL``, ``D_TREND``, ``TOP_K``, ``PE_WEIGHT``, ``LEARNING_RATE``,
``SOFT_ATTENTION_TEMP``) with the selected values before the full run.
"""

import torch


class Config:
    # ---------------- Input paths ----------------
    TRAIN_CSV = "Data/train.csv"
    TEST_CSV = "Data/test.csv"
    COVARIATES_DIR = "Data/covariates"
    BOUNDARY_SHP = "Data/boundary/boundary.shp"

    # ---------------- Output path ----------------
    OUTPUT_DIR = "results"

    # ---------------- Raster parameters ----------------
    RESOLUTION = 10
    NODATA = -9999

    # ---------------- Column configuration ----------------
    COORD_COLS = ["x", "y"]

    # Columns never treated as target variables.
    EXCLUDE_COLS = [
        "FID", "file_name", "latitude", "longitude", "x", "y",
        "dataset", "rgt", "segment_id", "segment__1", "cloud_flag",
    ]

    # If None, every numeric column not in EXCLUDE_COLS is a target.
    TARGET_COLS = None

    # ---------------- Yeo-Johnson lambda parameters ----------------
    # Per-variable lambda used to invert a Yeo-Johnson transform applied to
    # the target before interpolation. A variable absent from this dict is
    # treated as untransformed. These values are dataset-specific; replace
    # them with the lambdas fitted on your own data. The example values
    # below correspond to the ICESat-2/ATLAS variables used in the paper.
    YEOJOHNSON_LAMBDAS = {
        # --- signal-to-noise ---
        'snr': -1.267225,
        'asr': -14.436815,
        # --- orbit / angle ---
        'atlas_pa': -164.611329,
        'beam_azimu': 1.487962,
        'beam_coele': 96.884601,
        'solar_azim': 0.175823,
        'solar_elev': 1.167305,
        # --- photon counts ---
        'n_toc_phot': 0.166280,
        'n_seg_ph': -0.473997,
        'n_ca_photo': 0.633859,
        'n_te_photo': -0.144102,
        'photon_rat': -0.940196,
        'photon_r_1': -2.487588,
        # --- time ---
        'delta_time': -1.641344,
        'delta_ti_1': -1.592213,
        'delta_ti_2': -1.714031,
        # --- terrain ---
        'dem_h': 0.050576,
        'terrain_sl': -5.235899,
        # --- segment / index ---
        'ph_ndx_beg': 0.239517,
        'rgt': -0.373015,
        'segment_id': 1.131984,
        'segment__1': 1.132002,
        'segment_la': 4.471552,
        # --- sigma ---
        'sigma_atla': -1.801103,
        'sigma_topo': -1.299544,
        # --- canopy ---
        'canopy_ope': 0.044757,
        'centroid_h': 0.134680,
        'h_canopy': 0.151388,
        'h_canopy_a': -0.028204,
        'h_canopy_q': 0.016888,
        'h_canopy_u': -0.108823,
        'h_dif_cano': 0.141278,
        'h_dif_ref': 0.940320,
        'h_max_cano': 0.130178,
        'h_max_ca_1': -0.028106,
        'h_mean_can': -0.026152,
        'h_mean_c_1': 0.063431,
        'h_median_c': 0.033044,
        'h_median_1': 0.062869,
        'h_min_cano': 0.114127,
        'h_min_ca_1': -2.979462,
        'toc_roughn': -0.040077,
        # --- terrain height (h_te_*) ---
        'h_te_best_': 0.030668,
        'h_te_inter': 0.033718,
        'h_te_max': 0.122080,
        'h_te_mean': 0.139923,
        'h_te_media': 0.130376,
        'h_te_min': 0.128666,
        'h_te_mode': 0.125886,
        'h_te_rh25': 0.124404,
        'h_te_skew': 0.823229,
        'h_te_std': -0.332274,
        'h_te_uncer': -0.158500,
        # --- other ---
        'cloud_flag': 0.906873,
    }

    # Whether to invert the Yeo-Johnson transform on the predictions.
    USE_INVERSE_TRANSFORM = True
    # Whether to also write the transformed-domain raster alongside the
    # original-domain one.
    OUTPUT_BOTH_DOMAINS = True

    # ---------------- ADKN model parameters ----------------
    # (May be overwritten by the hyperparameter search.)
    D_MODEL = 64
    D_TREND = 8
    TOP_K = 10
    PE_WEIGHT = 0.5

    # ---------------- Artifact-suppression parameters ----------------
    # Soft attention replaces the hard top-k cutoff, removing spatial
    # discontinuities. Smooth positional encoding decays high-frequency
    # terms to reduce stripe artifacts.
    USE_SOFT_ATTENTION = True
    SOFT_ATTENTION_TEMP = 0.1
    USE_SMOOTH_PE = True
    PE_SMOOTH_FACTOR = 0.5

    # ---------------- Raster post-processing ----------------
    USE_POST_SMOOTHING = True
    SMOOTH_METHOD = 'adaptive'  # 'adaptive' | 'bilateral' | 'fft' | 'gaussian'
    SMOOTH_SIGMA = 1.5
    SMOOTH_PRESERVE_EDGES = True

    # ---------------- Training parameters ----------------
    EPOCHS = 300
    LEARNING_RATE = 0.0001
    BATCH_SIZE = 128
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED = 42

    # ---------------- Miscellaneous ----------------
    USE_COVARIATES = True
    EARLY_STOP_PATIENCE = 30
    GRID_BATCH_SIZE = 32768

    # ---------------- Covariate selection ----------------
    COV_SELECTION_METHOD = 'rf_importance'  # 'rf_importance' | 'correlation' | 'spearman' | 'none'
    COV_IMPORTANCE_THRESHOLD = 0.01
    COV_MAX_NUM = 10
    COV_MIN_NUM = 2
    COV_SAVE_SELECTION_REPORT = True

    # ---------------- Random forest (selection + trend) ----------------
    RF_N_ESTIMATORS = 100
    RF_MAX_DEPTH = 8
    RF_MIN_SAMPLES_LEAF = 10
    RF_MIN_SAMPLES_SPLIT = 20

    # ---------------- Regression kriging ----------------
    USE_REGRESSION_KRIGING = True
    TREND_MODEL = 'rf'  # 'rf' | 'linear'

    # ---------------- Automatic mode switching ----------------
    # If the trend surface is too weak, fall back to pure ADKN.
    MIN_TREND_R2_TRAIN = 0.15
    MIN_TREND_R2_TEST = 0.05
    AUTO_SWITCH_TO_ADKN = True

    # ---------------- Diagnostics ----------------
    VERBOSE_DIAGNOSTICS = True
    USE_CV_FOR_TREND = True
    CV_FOLDS = 5

    # ---------------- Numerical stability ----------------
    KRIGING_REGULARIZATION = 1e-6

    # ---------------- Prediction value constraints ----------------
    USE_VALUE_CONSTRAINTS = True
    CONSTRAINT_METHOD = 'auto'  # 'auto' | 'manual'
    CONSTRAINT_MIN = 0.0
    CONSTRAINT_MAX = None
    CONSTRAINT_PERCENTILE = (1, 99)
    PARAM_CONSTRAINTS = {}  # {param_name: (min, max)} overrides

    # ---------------- Scatter plot ----------------
    SCATTER_AUTO_DETECT_ZERO = True

    # ---------------- Hyperparameter optimization ----------------
    HYPEROPT_ENABLED = True
    HYPEROPT_N_TRIALS = 50
    HYPEROPT_TIMEOUT = None
    HYPEROPT_METRIC = 'R2'  # 'R2' | 'RMSE' | 'MAE'
    HYPEROPT_EPOCHS = 100
    HYPEROPT_EARLY_STOP = 15
    HYPEROPT_USE_OPTIMIZED = True
    HYPEROPT_TARGET_PARAMS = None  # None -> first three numeric targets

    # Search space consumed by the Optuna TPE sampler. Each entry is one of:
    #   {'type': 'categorical', 'choices': [...]}
    #   {'type': 'int', 'low': int, 'high': int, 'step': int}
    #   {'type': 'float', 'low': float, 'high': float, 'step': float | None}
    #   {'type': 'loguniform', 'low': float, 'high': float}
    HYPEROPT_SEARCH_SPACE = {
        'D_MODEL': {'type': 'categorical', 'choices': [32, 48, 64, 96, 128]},
        'D_TREND': {'type': 'int', 'low': 4, 'high': 16, 'step': 2},
        'TOP_K': {'type': 'int', 'low': 5, 'high': 30, 'step': 5},
        'PE_WEIGHT': {'type': 'float', 'low': 0.1, 'high': 0.9, 'step': 0.1},
        'LEARNING_RATE': {'type': 'loguniform', 'low': 1e-5, 'high': 1e-3},
        'SOFT_ATTENTION_TEMP': {'type': 'float', 'low': 0.05, 'high': 0.3, 'step': 0.05},
    }
