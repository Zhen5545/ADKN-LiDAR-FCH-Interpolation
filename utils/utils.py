"""Utility functions for the ADKN pipeline.

Groups everything that is not the network, the data loaders, or the run
driver: the Yeo-Johnson transform, the random-forest trend model, raster
post-smoothing, value constraints, metrics, error logging, and all plots.
"""

import gc
import os
import time

import numpy as np
import pandas as pd
import torch
from scipy import stats as scipy_stats
from scipy.ndimage import gaussian_filter
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import cross_val_score
from tqdm import tqdm


# ==================== Yeo-Johnson transform / inverse ====================
class YeoJohnsonTransformer:
    """Yeo-Johnson forward/inverse transform with numerical guards."""

    LAMBDA_TOLERANCE = 1e-6
    VALUE_TOLERANCE = 1e-10

    @staticmethod
    def get_lambda(param_name, config):
        if not hasattr(config, 'YEOJOHNSON_LAMBDAS') or config.YEOJOHNSON_LAMBDAS is None:
            return None
        return config.YEOJOHNSON_LAMBDAS.get(param_name, None)

    @staticmethod
    def inverse_transform(data, lmbda, nodata=-9999):
        if lmbda is None:
            return data

        result = np.array(data, dtype=np.float64).copy()

        if isinstance(nodata, (int, float)):
            valid_mask = (result != nodata) & np.isfinite(result)
        else:
            valid_mask = np.isfinite(result)

        if not np.any(valid_mask):
            return result

        y = result[valid_mask]
        x = np.zeros_like(y)

        eps = YeoJohnsonTransformer.VALUE_TOLERANCE
        lambda_tol = YeoJohnsonTransformer.LAMBDA_TOLERANCE

        pos_mask = y >= 0
        neg_mask = y < 0

        if np.any(pos_mask):
            y_pos = y[pos_mask]
            if np.abs(lmbda) < lambda_tol:
                y_clipped = np.clip(y_pos, -700, 700)
                x_pos = np.exp(y_clipped) - 1
            else:
                inner = lmbda * y_pos + 1
                inner = np.maximum(inner, eps)
                x_pos = np.power(inner, 1.0 / lmbda) - 1
            x[pos_mask] = x_pos

        if np.any(neg_mask):
            y_neg = y[neg_mask]
            if np.abs(lmbda - 2) < lambda_tol:
                y_clipped = np.clip(-y_neg, -700, 700)
                x_neg = 1 - np.exp(y_clipped)
            else:
                inner = (2 - lmbda) * (-y_neg) + 1
                inner = np.maximum(inner, eps)
                x_neg = 1 - np.power(inner, 1.0 / (2 - lmbda))
            x[neg_mask] = x_neg

        invalid_mask = ~np.isfinite(x)
        if np.any(invalid_mask):
            x[invalid_mask] = y[invalid_mask]

        result[valid_mask] = x
        return result

    @staticmethod
    def forward_transform(data, lmbda):
        if lmbda is None:
            return data

        result = np.array(data, dtype=np.float64).copy()
        valid_mask = np.isfinite(result)

        if not np.any(valid_mask):
            return result

        x = result[valid_mask]
        y = np.zeros_like(x)

        eps = YeoJohnsonTransformer.VALUE_TOLERANCE
        lambda_tol = YeoJohnsonTransformer.LAMBDA_TOLERANCE

        pos_mask = x >= 0
        neg_mask = x < 0

        if np.any(pos_mask):
            x_pos = x[pos_mask]
            if np.abs(lmbda) < lambda_tol:
                y_pos = np.log(np.maximum(x_pos + 1, eps))
            else:
                y_pos = (np.power(np.maximum(x_pos + 1, eps), lmbda) - 1) / lmbda
            y[pos_mask] = y_pos

        if np.any(neg_mask):
            x_neg = x[neg_mask]
            if np.abs(lmbda - 2) < lambda_tol:
                y_neg = -np.log(np.maximum(-x_neg + 1, eps))
            else:
                y_neg = -(np.power(np.maximum(-x_neg + 1, eps), 2 - lmbda) - 1) / (2 - lmbda)
            y[neg_mask] = y_neg

        result[valid_mask] = y
        return result

    @staticmethod
    def get_transform_description(lmbda):
        if lmbda is None:
            return 'None'
        return f'Yeo-Johnson (lambda={lmbda:.6f})'


# ==================== Scatter-plot zero-origin heuristic ====================
def should_start_from_zero(param_name, actuals=None, predictions=None):
    """Decide whether a scatter plot axis should start at zero."""
    param_lower = param_name.lower()

    negative_keywords = [
        'bias', 'error', 'residual', 'diff', 'delta', 'deviation',
        'offset', 'anomaly', 'change', 'temperature', 'temp', 'lst',
        'aspect', 'slope_aspect', 'zscore', 'z_score', 'standardized',
        'normalized', 'growth_rate', 'change_rate', 'elevation_change', 'dem_change',
        'skew', 'h_dif_ref', 'solar_elev',
    ]
    for keyword in negative_keywords:
        if keyword in param_lower:
            return False

    nonnegative_keywords = [
        'height', 'h_canopy', 'h_mean', 'h_max', 'h_min', 'h_median',
        'canopy_h', 'tree_height', 'rh_', 'rh25', 'rh50', 'rh75', 'rh90', 'rh95', 'rh98', 'rh100',
        'elev', 'elevation', 'altitude', 'dem',
        'cover', 'fcover', 'canopy_cover', 'crown_cover', 'closure',
        'density', 'stem_density', 'tree_density',
        'area', 'volume', 'basal_area', 'biomass', 'agb', 'bgb', 'carbon', 'stock',
        'lai', 'pai', 'fhd', 'fhd_normal', 'pgap', 'gap_fraction',
        'ndvi', 'evi', 'savi', 'ndwi', 'ndmi',
        'distance', 'dist', 'range', 'count', 'number', 'n_segments', 'n_points',
        'percent', 'percentage', 'ratio', 'fraction', 'proportion',
        'reflectance', 'transmittance', 'albedo',
        'roughness', 'texture', 'variance', 'std',
        'energy', 'intensity', 'power', 'amplitude', 'slope',
        'dbh', 'diameter', 'radius', 'width', 'length', 'depth',
        'age', 'year', 'day', 'weight', 'mass', 'flux', 'rate',
        'snr', 'asr', 'photon', 'sigma', 'centroid', 'canopy_ope', 'terrain_sl',
        'h_te_', 'toc_roughn', 'n_ca_photo', 'n_te_photo', 'n_toc_phot', 'n_seg_ph',
    ]
    for keyword in nonnegative_keywords:
        if keyword in param_lower:
            return True

    if actuals is not None and predictions is not None:
        all_data = np.concatenate([actuals, predictions])
        valid_data = all_data[np.isfinite(all_data)]
        if len(valid_data) > 0:
            min_val = np.min(valid_data)
            return not (min_val < -0.01)

    return True


def get_param_value_range(param_name):
    """Suggested (min, max) value range for a variable, or (None, None)."""
    param_lower = param_name.lower()

    fraction_keywords = ['cover', 'fcover', 'canopy_cover', 'crown_cover', 'closure',
                         'pgap', 'gap_fraction', 'fraction', 'proportion', 'canopy_ope']
    for keyword in fraction_keywords:
        if keyword in param_lower:
            return (0, 1)

    if 'percent' in param_lower or 'percentage' in param_lower:
        return (0, 100)

    if any(idx in param_lower for idx in ['ndvi', 'evi', 'savi']):
        return (-1, 1)

    height_keywords = ['height', 'h_canopy', 'h_mean', 'h_max', 'canopy_h',
                       'rh_', 'rh25', 'rh50', 'rh75', 'rh90', 'rh95', 'rh98', 'rh100',
                       'h_te_', 'centroid_h', 'dem_h']
    for keyword in height_keywords:
        if keyword in param_lower:
            return (0, None)

    if any(idx in param_lower for idx in ['lai', 'pai', 'fhd']):
        return (0, None)
    if any(idx in param_lower for idx in ['biomass', 'agb', 'carbon', 'stock', 'volume']):
        return (0, None)
    if any(idx in param_lower for idx in ['density', 'count', 'number', 'n_']):
        return (0, None)
    if any(idx in param_lower for idx in ['snr', 'asr', 'photon', 'sigma', 'roughn']):
        return (0, None)

    return (None, None)


# ==================== Error logger ====================
class ErrorLogger:
    def __init__(self, output_dir):
        self.log_path = os.path.join(output_dir, 'errors.log')
        with open(self.log_path, 'w', encoding='utf-8') as f:
            f.write(f"Error log - {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 70 + "\n\n")

    def log(self, param_name, error_msg, stack_trace=None):
        with open(self.log_path, 'a', encoding='utf-8') as f:
            f.write(f"\n{'=' * 50}\n")
            f.write(f"Parameter: {param_name}\n")
            f.write(f"Time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Error: {error_msg}\n")
            if stack_trace:
                f.write(f"\nTraceback:\n{stack_trace}\n")


def clear_gpu_memory():
    """Release cached GPU memory."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


# ==================== Prediction value constraints ====================
def apply_value_constraints(predictions, param_name, config, train_values=None,
                            is_original_domain=False):
    """Clip predictions to a plausible range and replace non-finite values."""
    if not config.USE_VALUE_CONSTRAINTS:
        return predictions

    predictions = np.array(predictions).copy()

    invalid_mask = ~np.isfinite(predictions)
    if np.any(invalid_mask):
        if train_values is not None:
            valid_train = train_values[np.isfinite(train_values)]
            fill_value = np.median(valid_train) if len(valid_train) > 0 else 0
        else:
            fill_value = 0
        predictions[invalid_mask] = fill_value

    if hasattr(config, 'PARAM_CONSTRAINTS') and param_name in config.PARAM_CONSTRAINTS:
        min_val, max_val = config.PARAM_CONSTRAINTS[param_name]
    elif config.CONSTRAINT_METHOD == 'auto' and train_values is not None:
        suggested_min, suggested_max = get_param_value_range(param_name)
        valid_train = train_values[np.isfinite(train_values)]
        if len(valid_train) > 0:
            p_low, p_high = config.CONSTRAINT_PERCENTILE
            data_min = np.percentile(valid_train, p_low)
            data_max = np.percentile(valid_train, p_high)
            range_extend = (data_max - data_min) * 0.1

            if suggested_min is not None:
                min_val = max(suggested_min, data_min - range_extend)
            else:
                min_val = data_min - range_extend

            if suggested_max is not None:
                max_val = min(suggested_max, data_max + range_extend)
            else:
                max_val = data_max + range_extend
        else:
            min_val, max_val = suggested_min, suggested_max
    elif config.CONSTRAINT_METHOD == 'manual':
        min_val = config.CONSTRAINT_MIN
        max_val = config.CONSTRAINT_MAX
    else:
        min_val, max_val = None, None

    n_clipped_low = 0
    n_clipped_high = 0

    if min_val is not None:
        mask_low = predictions < min_val
        n_clipped_low = np.sum(mask_low)
        predictions[mask_low] = min_val

    if max_val is not None:
        mask_high = predictions > max_val
        n_clipped_high = np.sum(mask_high)
        predictions[mask_high] = max_val

    if n_clipped_low > 0 or n_clipped_high > 0:
        total = len(predictions)
        pct_low = n_clipped_low / total * 100
        pct_high = n_clipped_high / total * 100

        if min_val is not None and max_val is not None:
            range_str = f"[{min_val:.3f}, {max_val:.3f}]"
        elif min_val is not None:
            range_str = f"[{min_val:.3f}, inf)"
        elif max_val is not None:
            range_str = f"(-inf, {max_val:.3f}]"
        else:
            range_str = "unconstrained"

        domain_str = "original" if is_original_domain else "transformed"
        tqdm.write(f"    [constraint-{domain_str}] range {range_str}: "
                   f"low-clipped {n_clipped_low} ({pct_low:.1f}%), "
                   f"high-clipped {n_clipped_high} ({pct_high:.1f}%)")

    return predictions


# ==================== Raster post-processing smoothers ====================
class RasterSmoother:
    """Raster post-processing to suppress artifacts."""

    @staticmethod
    def adaptive_smooth(data, sigma=1.5, preserve_edges=True, nodata=-9999):
        mask = data != nodata
        data_filled = np.where(mask, data, np.nan)

        if not preserve_edges:
            smoothed = gaussian_filter(np.nan_to_num(data_filled, nan=0), sigma=sigma)
            smoothed[~mask] = nodata
            return smoothed

        from scipy.ndimage import sobel
        data_for_edge = np.nan_to_num(data_filled, nan=np.nanmean(data_filled))

        gx = sobel(data_for_edge, axis=1)
        gy = sobel(data_for_edge, axis=0)
        gradient_magnitude = np.sqrt(gx ** 2 + gy ** 2)

        grad_max = np.percentile(gradient_magnitude[mask], 95)
        if grad_max > 0:
            gradient_norm = np.clip(gradient_magnitude / grad_max, 0, 1)
        else:
            gradient_norm = np.zeros_like(gradient_magnitude)

        smooth_weak = gaussian_filter(data_for_edge, sigma=sigma * 0.5)
        smooth_medium = gaussian_filter(data_for_edge, sigma=sigma)
        smooth_strong = gaussian_filter(data_for_edge, sigma=sigma * 2)

        alpha = gradient_norm ** 0.5
        smoothed = (alpha * smooth_weak + (1 - alpha) * 0.5 * (smooth_medium + smooth_strong))
        smoothed[~mask] = nodata
        return smoothed

    @staticmethod
    def bilateral_approximation(data, sigma_space=2, sigma_intensity=None, nodata=-9999):
        mask = data != nodata
        data_filled = np.where(mask, data, np.nan)

        if sigma_intensity is None:
            valid_data = data[mask]
            sigma_intensity = np.std(valid_data) * 0.3 if len(valid_data) > 0 else 1.0

        data_for_filter = np.nan_to_num(data_filled, nan=np.nanmean(data_filled))
        spatial_smooth = gaussian_filter(data_for_filter, sigma=sigma_space)
        intensity_diff = np.abs(data_for_filter - spatial_smooth)
        intensity_weight = np.exp(-intensity_diff ** 2 / (2 * sigma_intensity ** 2 + 1e-10))

        smoothed = intensity_weight * data_for_filter + (1 - intensity_weight) * spatial_smooth
        smoothed[~mask] = nodata
        return smoothed

    @staticmethod
    def remove_stripe_artifacts(data, nodata=-9999):
        mask = data != nodata
        data_filled = np.where(mask, data, np.nan)
        data_for_fft = np.nan_to_num(data_filled, nan=np.nanmean(data_filled))

        f_transform = np.fft.fft2(data_for_fft)
        f_shift = np.fft.fftshift(f_transform)

        rows, cols = data.shape
        crow, ccol = rows // 2, cols // 2

        y, x = np.ogrid[:rows, :cols]
        distance = np.sqrt((x - ccol) ** 2 + (y - crow) ** 2)

        cutoff_high = min(rows, cols) * 0.4
        filter_mask = np.ones((rows, cols))
        filter_mask = np.where(distance > cutoff_high,
                               np.exp(-((distance - cutoff_high) / (cutoff_high * 0.3 + 1e-10)) ** 2),
                               filter_mask)

        f_shift_filtered = f_shift * filter_mask
        f_ishift = np.fft.ifftshift(f_shift_filtered)
        img_back = np.fft.ifft2(f_ishift)
        smoothed = np.real(img_back)
        smoothed[~mask] = nodata
        return smoothed


# ==================== Trend model (regression kriging) ====================
class TrendModel:
    def __init__(self, model_type='rf', n_estimators=100, max_depth=8,
                 min_samples_leaf=10, min_samples_split=20):
        self.model_type = model_type
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.min_samples_split = min_samples_split
        self.model = None
        self.is_fitted = False
        self.cv_score = None
        self.cv_std = None
        self.train_r2 = None
        self.feature_importances = None

    def fit(self, covariates, target, use_cv=True, cv_folds=5):
        if covariates is None or len(covariates) == 0:
            self.is_fitted = False
            return self

        if self.model_type == 'rf':
            self.model = RandomForestRegressor(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                min_samples_split=self.min_samples_split,
                random_state=42, n_jobs=-1)
        elif self.model_type == 'linear':
            from sklearn.linear_model import Ridge
            self.model = Ridge(alpha=1.0)
        else:
            self.model = RandomForestRegressor(
                n_estimators=self.n_estimators, max_depth=self.max_depth,
                min_samples_leaf=self.min_samples_leaf,
                random_state=42, n_jobs=-1)

        if use_cv and len(covariates) >= cv_folds * 10:
            try:
                cv_scores = cross_val_score(self.model, covariates, target,
                                            cv=cv_folds, scoring='r2', n_jobs=-1)
                self.cv_score = np.mean(cv_scores)
                self.cv_std = np.std(cv_scores)
            except Exception as e:
                tqdm.write(f"    [warn] cross-validation failed: {e}")
                self.cv_score = None
                self.cv_std = None

        self.model.fit(covariates, target)
        self.is_fitted = True

        train_pred = self.model.predict(covariates)
        ss_res = np.sum((target - train_pred) ** 2)
        ss_tot = np.sum((target - target.mean()) ** 2)
        self.train_r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        if hasattr(self.model, 'feature_importances_'):
            self.feature_importances = self.model.feature_importances_

        return self

    def predict(self, covariates):
        if not self.is_fitted or covariates is None:
            return None
        return self.model.predict(covariates)

    def get_residuals(self, covariates, target):
        if not self.is_fitted:
            return target
        trend_pred = self.predict(covariates)
        return target - trend_pred

    def get_diagnostics(self):
        return {
            'is_fitted': self.is_fitted,
            'train_r2': self.train_r2,
            'cv_score': self.cv_score,
            'cv_std': self.cv_std,
            'feature_importances': self.feature_importances,
        }


# ==================== Metrics ====================
def calculate_metrics(predictions, actuals):
    predictions = np.array(predictions).flatten()
    actuals = np.array(actuals).flatten()

    valid = np.isfinite(predictions) & np.isfinite(actuals)
    predictions = predictions[valid]
    actuals = actuals[valid]

    if len(predictions) == 0:
        return {'R2': 0, 'RMSE': np.inf, 'MAE': np.inf, 'BIAS': 0, 'N': 0}

    rmse = np.sqrt(np.mean((predictions - actuals) ** 2))
    mae = np.mean(np.abs(predictions - actuals))
    bias = np.mean(predictions - actuals)

    ss_res = np.sum((actuals - predictions) ** 2)
    ss_tot = np.sum((actuals - actuals.mean()) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

    return {
        'RMSE': round(rmse, 3),
        'MAE': round(mae, 3),
        'BIAS': round(bias, 3),
        'R2': round(r2, 3),
        'N': len(predictions),
    }


# ==================== Plots ====================
def plot_scatter_with_metrics(predictions, actuals, output_dir, param_name, mode='RK',
                              auto_detect_zero=True, file_suffix=''):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from scipy import stats
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['mathtext.fontset'] = 'stix'
    except ImportError:
        return

    predictions = np.array(predictions).flatten()
    actuals = np.array(actuals).flatten()

    valid_mask = np.isfinite(predictions) & np.isfinite(actuals)
    predictions = predictions[valid_mask]
    actuals = actuals[valid_mask]

    if len(predictions) == 0 or len(actuals) == 0:
        tqdm.write(f"    [warn] {param_name}: no valid data, skipping scatter plot")
        return

    if np.std(actuals) < 1e-10 or np.std(predictions) < 1e-10:
        tqdm.write(f"    [warn] {param_name}: zero variance, skipping scatter plot")
        return

    metrics = calculate_metrics(predictions, actuals)

    fig, ax = plt.subplots(figsize=(7, 7))

    color = '#5DADE2' if mode == 'RK' else '#E74C3C'
    ax.scatter(actuals, predictions, alpha=0.6, s=30, c=color, edgecolors='none')

    if auto_detect_zero:
        start_from_zero = should_start_from_zero(param_name, actuals, predictions)
    else:
        start_from_zero = False

    if start_from_zero:
        plot_min = 0
        max_val = max(actuals.max(), predictions.max())
        margin = max_val * 0.05
        if margin < 1e-10:
            margin = 1
        plot_max = max_val + margin
    else:
        min_val = min(actuals.min(), predictions.min())
        max_val = max(actuals.max(), predictions.max())
        margin = (max_val - min_val) * 0.05
        if margin < 1e-10:
            margin = 1
        plot_min, plot_max = min_val - margin, max_val + margin

    ax.plot([plot_min, plot_max], [plot_min, plot_max], 'r--', linewidth=1.5, label='1:1 Line')

    try:
        slope, intercept, _, _, _ = stats.linregress(actuals, predictions)
        x_line = np.array([plot_min, plot_max])
        y_line = slope * x_line + intercept
        ax.plot(x_line, y_line, 'b-', linewidth=1.5, label=f'Fit: y={slope:.2f}x+{intercept:.2f}')
    except Exception:
        pass

    ax.set_xlim(plot_min, plot_max)
    ax.set_ylim(plot_min, plot_max)
    ax.set_xlabel('Observed', fontsize=12)
    ax.set_ylabel('Predicted', fontsize=12)
    ax.grid(True, alpha=0.3)

    textstr = (f'{param_name}\n'
               '$\\mathit{R}^2$' + f' = {metrics["R2"]:.3f}\n'
               '$\\mathit{RMSE}$' + f' = {metrics["RMSE"]:.3f}\n'
               '$\\mathit{MAE}$' + f' = {metrics["MAE"]:.3f}\n'
               '$\\mathit{BIAS}$' + f' = {metrics["BIAS"]:.3f}\n'
               '$\\mathit{N}$' + f' = {metrics["N"]}')

    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=11,
            verticalalignment='top', color='black',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor='black'))

    ax.set_aspect('equal')
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{param_name}{file_suffix}.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_feature_importance(selection_info, output_dir, param_name, threshold=0.01):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        from matplotlib.patches import Patch
        plt.rcParams['font.family'] = 'Times New Roman'
        plt.rcParams['mathtext.fontset'] = 'stix'
        plt.rcParams['axes.linewidth'] = 1.2
    except ImportError:
        return

    if not selection_info or 'all_scores' not in selection_info:
        return

    all_scores = selection_info['all_scores']
    selected_names = selection_info.get('selected_names', [])
    if not all_scores:
        return

    sorted_items = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)
    names = [item[0] for item in sorted_items]
    scores = [item[1] for item in sorted_items]
    is_selected = [name in selected_names for name in names]

    colors = ['#2E86AB' if sel else '#B0B0B0' for sel in is_selected]
    edge_colors = ['#1A5276' if sel else '#707070' for sel in is_selected]

    n_features = len(names)
    fig_height = max(6, n_features * 0.4 + 2)
    fig, ax = plt.subplots(figsize=(10, fig_height))

    y_pos = np.arange(n_features)
    bars = ax.barh(y_pos, scores, height=0.7, color=colors, edgecolor=edge_colors, linewidth=1.2)

    max_score = max(scores) if scores else 1
    for i, (bar, score, selected) in enumerate(zip(bars, scores, is_selected)):
        label_x = score + max_score * 0.02
        fontweight = 'bold' if selected else 'normal'
        color = '#1A5276' if selected else '#505050'
        ax.text(label_x, i, f'{score:.3f}', va='center', ha='left',
                fontsize=10, fontweight=fontweight, color=color)

    ax.axvline(x=threshold, color='#E74C3C', linestyle='--', linewidth=1.5)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=11)
    ax.invert_yaxis()
    ax.set_xlim(0, max_score * 1.25)
    ax.set_xlabel('Feature Importance', fontsize=12, fontweight='bold')
    ax.set_title(f'Feature Importance: {param_name}', fontsize=14, fontweight='bold', pad=15)

    ax.xaxis.grid(True, linestyle='--', alpha=0.5, color='gray')
    ax.set_axisbelow(True)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)

    legend_elements = [
        Patch(facecolor='#2E86AB', edgecolor='#1A5276', linewidth=1.2, label='Selected'),
        Patch(facecolor='#B0B0B0', edgecolor='#707070', linewidth=1.2, label='Not Selected'),
    ]
    ax.legend(handles=legend_elements, loc='lower right', frameon=True, fontsize=10)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f'{param_name}_feature_importance.png'), dpi=300, bbox_inches='tight')
    plt.close()


def plot_overall_performance(all_results, output_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.family'] = 'Times New Roman'
    except ImportError:
        return

    if not all_results:
        return

    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['R2'], reverse=True)
    names = [x[0] for x in sorted_results]
    r2s = [x[1]['R2'] for x in sorted_results]
    modes = [x[1].get('mode', 'RK') for x in sorted_results]

    colors = []
    for r in r2s:
        if r >= 0.7:
            colors.append('#70AD47')
        elif r >= 0.5:
            colors.append('#FFC000')
        elif r >= 0:
            colors.append('#5DADE2')
        else:
            colors.append('#E74C3C')

    fig, ax = plt.subplots(figsize=(12, max(8, len(names) * 0.35)))
    bars = ax.barh(range(len(names)), r2s, color=colors, height=0.7)

    for i, (bar, mode, r2) in enumerate(zip(bars, modes, r2s)):
        if r2 >= 0:
            label = f'{mode}'
            color = 'black'
        else:
            label = f'{mode} (skipped)'
            color = '#E74C3C'
        ax.text(max(0, r2) + 0.02, i, label, va='center', fontsize=8, color=color)

    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlabel('$R^2$ Score', fontsize=12)
    ax.set_title('Model Performance Summary (Original Domain)', fontsize=14, fontweight='bold')
    ax.axvline(0.7, color='green', linestyle='--', alpha=0.5, label='Excellent (0.7)')
    ax.axvline(0.5, color='orange', linestyle='--', alpha=0.5, label='Good (0.5)')
    ax.axvline(0, color='red', linestyle='-', alpha=0.8, linewidth=2, label='Raster threshold (0)')
    ax.legend(loc='lower right')
    ax.invert_yaxis()

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'overall_performance.png'), dpi=300)
    plt.close()


def plot_hyperopt_curve(optimization_history, output_dir, metric_name='R2'):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        plt.rcParams['font.family'] = 'Times New Roman'
    except ImportError:
        return

    if not optimization_history:
        return

    trials = [h['trial'] for h in optimization_history]
    scores = [h['score'] for h in optimization_history]

    best_so_far = []
    current_best = -np.inf
    for s in scores:
        if s > current_best:
            current_best = s
        best_so_far.append(current_best)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.scatter(trials, scores, alpha=0.5, s=30, c='#5DADE2', label='Trial Score')
    ax.plot(trials, best_so_far, 'r-', linewidth=2, label='Best So Far')
    ax.set_xlabel('Trial', fontsize=12)
    ax.set_ylabel(f'{metric_name}', fontsize=12)
    ax.set_title('Hyperparameter Optimization Progress', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'hyperopt_optimization_curve.png'), dpi=300)
    plt.close()
