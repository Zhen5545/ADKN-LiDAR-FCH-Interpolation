"""Data loading and covariate handling.

This module groups everything that touches the raw data:

- :class:`DataSet`          : scales coordinates, features, and the target.
- :class:`CovariateHandler` : reads covariate rasters and the study-area
                              boundary, samples covariates at points, and
                              builds the prediction grid.
- :class:`CovariateSelector`: ranks and selects covariates per target
                              variable (random-forest importance by default).
"""

import glob
import os

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.ensemble import RandomForestRegressor
from scipy import stats as scipy_stats
from tqdm import tqdm


class DataSet:
    """Scales a train/test pair for the ADKN model.

    Coordinates are min-max scaled to [0, 1]; features and the target are
    standardized. Scalers fitted on the training split are reused on the test
    split and later on the prediction grid.
    """

    def __init__(self, train_data, test_data):
        self.train_data = train_data
        self.test_data = test_data
        self.train_num = len(train_data)
        self.test_num = len(test_data)

    def scaler_data(self):
        self.scaler_coods = MinMaxScaler(feature_range=(0, 1))
        self.scaler_features = StandardScaler()
        self.scaler_label = StandardScaler()

        data_train_scaler = self.train_data.copy()
        data_test_scaler = self.test_data.copy()

        data_train_scaler.index = range(len(self.train_data))
        data_test_scaler.index = range(len(self.test_data))

        data_train_scaler.insert(0, '_idx_', range(len(self.train_data)))
        data_test_scaler.insert(0, '_idx_', range(len(self.test_data)))

        coord_cols = data_train_scaler.columns[1:3]
        data_train_scaler[coord_cols] = self.scaler_coods.fit_transform(self.train_data[coord_cols].values)
        data_test_scaler[coord_cols] = self.scaler_coods.transform(self.test_data[coord_cols].values)

        feature_cols = data_train_scaler.columns[3:-1]
        if len(feature_cols) > 0:
            data_train_scaler[feature_cols] = self.scaler_features.fit_transform(self.train_data[feature_cols].values)
            data_test_scaler[feature_cols] = self.scaler_features.transform(self.test_data[feature_cols].values)
        else:
            # Coordinate-only case: give the feature scaler a trivial identity.
            self.scaler_features.fit(np.zeros((1, 1)))
            self.scaler_features.mean_ = np.array([0.0])
            self.scaler_features.scale_ = np.array([1.0])

        target_col = data_train_scaler.columns[-1]
        data_train_scaler[target_col] = self.scaler_label.fit_transform(
            self.train_data[target_col].values.reshape(-1, 1))
        data_test_scaler[target_col] = self.scaler_label.transform(
            self.test_data[target_col].values.reshape(-1, 1))

        return {'train': data_train_scaler, 'test': data_test_scaler}


class CovariateHandler:
    """Loads covariate rasters and the boundary, and samples them."""

    def __init__(self, covariates_dir, boundary_shp=None):
        self.covariates_dir = covariates_dir
        self.boundary_shp = boundary_shp
        self.covariate_data = {}
        self.covariate_names = []
        self.reference_transform = None
        self.reference_crs = None
        self.bounds = None
        self.mask = None

    def load_covariates(self):
        import rasterio

        tif_files = glob.glob(os.path.join(self.covariates_dir, "*.tif"))
        tif_files += glob.glob(os.path.join(self.covariates_dir, "*.TIF"))
        if not tif_files:
            return False

        unique_files = {}
        for tif_path in tif_files:
            name = os.path.splitext(os.path.basename(tif_path))[0].lower()
            unique_files.setdefault(name, tif_path)

        print(f"  Found {len(unique_files)} covariate(s):")

        for name, tif_path in sorted(unique_files.items()):
            try:
                with rasterio.open(tif_path) as src:
                    data = src.read(1).astype(np.float32)
                    if src.nodata is not None:
                        data[data == src.nodata] = np.nan

                    self.covariate_data[name] = {
                        'data': data, 'transform': src.transform,
                        'crs': src.crs, 'bounds': src.bounds,
                    }
                    self.covariate_names.append(name)

                    if self.reference_transform is None:
                        self.reference_transform = src.transform
                        self.reference_crs = src.crs
                        self.bounds = src.bounds

                    print(f"    [ok] {name}")
            except Exception as e:
                print(f"    [fail] {name}: {e}")

        return len(self.covariate_data) > 0

    def load_boundary_mask(self, resolution):
        if self.boundary_shp is None or not os.path.exists(self.boundary_shp):
            return None
        try:
            import geopandas as gpd
            from rasterio import features
            from affine import Affine

            gdf = gpd.read_file(self.boundary_shp)
            bounds = gdf.total_bounds
            self.bounds = bounds

            width = int((bounds[2] - bounds[0]) / resolution) + 1
            height = int((bounds[3] - bounds[1]) / resolution) + 1

            transform = Affine.translation(bounds[0], bounds[3]) * Affine.scale(resolution, -resolution)
            self.reference_transform = transform

            shapes = [(geom, 1) for geom in gdf.geometry]
            mask = features.rasterize(
                shapes, out_shape=(height, width), transform=transform, fill=0, dtype=np.uint8)
            self.mask = mask.astype(bool)
            self.output_shape = (height, width)

            print(f"  Boundary mask: {width}x{height}")
            return self.mask
        except Exception as e:
            print(f"  Warning: failed to load boundary - {e}")
            return None

    def sample_at_points(self, coords):
        """Sample every covariate at the given (x, y) points."""
        n_points = len(coords)
        n_covariates = len(self.covariate_names)
        if n_covariates == 0:
            return None

        covariate_values = np.zeros((n_points, n_covariates), dtype=np.float32)
        for i, name in enumerate(self.covariate_names):
            cov_info = self.covariate_data[name]
            data = cov_info['data']
            transform = cov_info['transform']

            for j, (x, y) in enumerate(coords):
                col = int((x - transform.c) / transform.a)
                row = int((y - transform.f) / transform.e)
                if 0 <= row < data.shape[0] and 0 <= col < data.shape[1]:
                    val = data[row, col]
                    covariate_values[j, i] = val if np.isfinite(val) else 0
                else:
                    covariate_values[j, i] = 0
        return covariate_values

    def sample_at_points_selected(self, coords, selected_names):
        """Sample only the named covariates at the given points."""
        if not selected_names:
            return None

        n_points = len(coords)
        covariate_values = np.zeros((n_points, len(selected_names)), dtype=np.float32)
        for i, name in enumerate(selected_names):
            if name not in self.covariate_data:
                continue
            cov_info = self.covariate_data[name]
            data = cov_info['data']
            transform = cov_info['transform']

            for j, (x, y) in enumerate(coords):
                col = int((x - transform.c) / transform.a)
                row = int((y - transform.f) / transform.e)
                if 0 <= row < data.shape[0] and 0 <= col < data.shape[1]:
                    val = data[row, col]
                    covariate_values[j, i] = val if np.isfinite(val) else 0
                else:
                    covariate_values[j, i] = 0
        return covariate_values

    def get_grid_covariates_selected(self, resolution, selected_names):
        """Build the prediction grid and sample the named covariates on it."""
        if self.bounds is None:
            return None, None, None

        x_min, y_min, x_max, y_max = self.bounds
        cols = int((x_max - x_min) / resolution) + 1
        rows = int((y_max - y_min) / resolution) + 1

        max_size = 2000
        if cols > max_size or rows > max_size:
            scale = max_size / max(cols, rows)
            cols = int(cols * scale)
            rows = int(rows * scale)

        x_coords = np.linspace(x_min, x_max, cols)
        y_coords = np.linspace(y_max, y_min, rows)
        xx, yy = np.meshgrid(x_coords, y_coords)
        grid_points = np.column_stack([xx.flatten(), yy.flatten()])

        grid_covariates = self.sample_at_points_selected(grid_points, selected_names)
        return grid_points, grid_covariates, (rows, cols)


class CovariateSelector:
    """Ranks and selects covariates for a target variable.

    Supported methods: ``'rf_importance'`` (random-forest impurity
    importance), ``'correlation'`` (absolute Pearson r), ``'spearman'``
    (absolute Spearman rho), and ``'none'`` (keep all).
    """

    def __init__(self, method='rf_importance', threshold=0.01, max_num=10, min_num=2,
                 rf_n_estimators=100, rf_max_depth=8, rf_min_samples_leaf=10):
        self.method = method
        self.threshold = threshold
        self.max_num = max_num
        self.min_num = min_num
        self.rf_n_estimators = rf_n_estimators
        self.rf_max_depth = rf_max_depth
        self.rf_min_samples_leaf = rf_min_samples_leaf
        self.selection_history = {}

    def select(self, covariates, target, covariate_names, param_name):
        if self.method == 'none' or covariates is None or len(covariate_names) == 0:
            return covariates, covariate_names, {'method': 'none', 'all_used': True}

        n_samples, n_covariates = covariates.shape

        valid_mask = ~np.isnan(target)
        for i in range(n_covariates):
            valid_mask &= ~np.isnan(covariates[:, i])

        if valid_mask.sum() < 30:
            tqdm.write(f"    [warn] Too few valid samples ({valid_mask.sum()}); keeping all covariates")
            return covariates, covariate_names, {'method': 'insufficient_data', 'all_used': True}

        covariates_valid = covariates[valid_mask]
        target_valid = target[valid_mask]

        if self.method == 'rf_importance':
            scores = self._rf_importance(covariates_valid, target_valid, covariate_names)
        elif self.method == 'correlation':
            scores = self._correlation(covariates_valid, target_valid, covariate_names)
        elif self.method == 'spearman':
            scores = self._spearman(covariates_valid, target_valid, covariate_names)
        else:
            scores = [(name, i, 1.0, 'unknown_method') for i, name in enumerate(covariate_names)]

        scores.sort(key=lambda x: x[2], reverse=True)

        selected = []
        for name, idx, score, status in scores:
            if len(selected) >= self.max_num:
                break
            if score >= self.threshold or len(selected) < self.min_num:
                selected.append((name, idx, score, status))

        if len(selected) < self.min_num:
            for entry in scores:
                if entry not in selected:
                    selected.append(entry)
                if len(selected) >= self.min_num:
                    break

        selected.sort(key=lambda x: x[1])

        selected_indices = [x[1] for x in selected]
        selected_names = [x[0] for x in selected]
        selected_scores = {x[0]: x[2] for x in selected}

        selection_info = {
            'method': self.method,
            'threshold': self.threshold,
            'total_covariates': n_covariates,
            'selected_count': len(selected),
            'selected_names': selected_names,
            'selected_scores': selected_scores,
            'all_scores': {name: score for name, idx, score, status in scores},
            'rejected': [(name, score) for name, idx, score, status in scores
                         if name not in selected_names],
        }
        self.selection_history[param_name] = selection_info

        if len(selected_indices) > 0:
            return covariates[:, selected_indices], selected_names, selection_info
        return None, [], selection_info

    def _rf_importance(self, covariates, target, covariate_names):
        scores = []
        try:
            rf = RandomForestRegressor(
                n_estimators=self.rf_n_estimators,
                max_depth=self.rf_max_depth,
                min_samples_leaf=self.rf_min_samples_leaf,
                random_state=42,
                n_jobs=-1,
            )
            rf.fit(covariates, target)
            importances = rf.feature_importances_
            for i, name in enumerate(covariate_names):
                scores.append((name, i, importances[i], 'ok'))
        except Exception as e:
            tqdm.write(f"    [warn] RF importance failed: {e}; falling back to correlation")
            return self._correlation(covariates, target, covariate_names)
        return scores

    def _correlation(self, covariates, target, covariate_names):
        scores = []
        for i, name in enumerate(covariate_names):
            try:
                if np.std(covariates[:, i]) < 1e-10:
                    scores.append((name, i, 0.0, 'zero_variance'))
                else:
                    r, _ = scipy_stats.pearsonr(covariates[:, i], target)
                    scores.append((name, i, abs(r) if np.isfinite(r) else 0.0, 'ok'))
            except Exception:
                scores.append((name, i, 0.0, 'error'))
        return scores

    def _spearman(self, covariates, target, covariate_names):
        scores = []
        for i, name in enumerate(covariate_names):
            try:
                if np.std(covariates[:, i]) < 1e-10:
                    scores.append((name, i, 0.0, 'zero_variance'))
                else:
                    r, _ = scipy_stats.spearmanr(covariates[:, i], target)
                    scores.append((name, i, abs(r) if np.isfinite(r) else 0.0, 'ok'))
            except Exception:
                scores.append((name, i, 0.0, 'error'))
        return scores

    def save_report(self, output_dir):
        if not self.selection_history:
            return
        report_path = os.path.join(output_dir, 'covariate_selection_report.csv')
        rows = []
        for param_name, info in self.selection_history.items():
            for cov_name, score in info['all_scores'].items():
                rows.append({
                    'parameter': param_name,
                    'covariate': cov_name,
                    'importance_score': round(score, 3),
                    'selected': cov_name in info['selected_names'],
                    'method': info['method'],
                    'threshold': info['threshold'],
                })
        pd.DataFrame(rows).to_csv(report_path, index=False, encoding='utf-8-sig')
        print(f"\nCovariate selection report saved: {report_path}")
