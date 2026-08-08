"""Training loop and grid interpolation for the ADKN pipeline.

- ``train_model``      : trains the ADKN network with early stopping.
- ``interpolate_grid`` : predicts over the study-area grid, applies optional
                         regression-kriging trend, post-smoothing, and the
                         Yeo-Johnson inverse transform, then writes GeoTIFFs.
"""

import os

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from model.net import RMSE
from utils.utils import RasterSmoother, YeoJohnsonTransformer, apply_value_constraints


def train_model(model, dataset, data_scaler, config, device, param_name, is_residual=True,
                epochs=None, early_stop_patience=None, learning_rate=None, verbose=True):
    """Train the ADKN model. Returns ``(model, best_val_loss)``."""
    model = model.to(device)

    epochs = epochs if epochs is not None else config.EPOCHS
    early_stop_patience = early_stop_patience if early_stop_patience is not None else config.EARLY_STOP_PATIENCE
    learning_rate = learning_rate if learning_rate is not None else config.LEARNING_RATE

    train_data = data_scaler['train']
    known_coods = torch.from_numpy(train_data.values[:, 1:3].astype(np.float32)).to(device)
    known_features = torch.from_numpy(train_data.values[:, 3:].astype(np.float32)).to(device)
    model.cal_pe_know(known_features, known_coods)

    test_data = data_scaler['test']
    test_coods = torch.from_numpy(test_data.values[:, 1:3].astype(np.float32)).to(device)
    test_features = torch.from_numpy(test_data.values[:, 3:].astype(np.float32)).to(device)
    model.cal_pe_unknow(test_features, test_coods)

    train_loader = DataLoader(train_data.values.astype(np.float32), shuffle=True,
                              batch_size=config.BATCH_SIZE, drop_last=False)
    test_loader = DataLoader(test_data.values.astype(np.float32), shuffle=False,
                             batch_size=config.BATCH_SIZE, drop_last=False)

    criterion = RMSE()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate, weight_decay=0)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, 'min', factor=0.8, patience=5, min_lr=1e-6)

    best_loss = float('inf')
    best_state = None
    patience_counter = 0

    if verbose:
        desc = "    Training residual model" if is_residual else "    Training ADKN model"
        pbar = tqdm(range(epochs), desc=desc, ncols=100,
                    bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]')
    else:
        pbar = range(epochs)

    for epoch in pbar:
        model.train()
        train_losses = []

        for batch in train_loader:
            batch = batch.to(device)
            idx = batch[:, 0].long()
            input_coods = batch[:, 1:3]
            input_features = batch[:, 3:].clone()
            input_features[:, -1] = 0
            target = batch[:, -1]

            input_pe = model.pe_know[idx]

            optimizer.zero_grad()
            output, _ = model(input_coods, input_features, input_pe, known_coods, known_features)
            loss = criterion(output, target)

            if not (torch.isnan(loss) or torch.isinf(loss)):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                train_losses.append(loss.item())

        if len(train_losses) == 0:
            continue

        model.eval()
        test_losses = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(device)
                idx = batch[:, 0].long()
                input_coods = batch[:, 1:3]
                input_features = batch[:, 3:].clone()
                input_features[:, -1] = 0
                target = batch[:, -1]

                input_pe = model.pe_unknow[idx]
                output, _ = model(input_coods, input_features, input_pe, known_coods, known_features)
                test_loss = criterion(output, target)

                if not (torch.isnan(test_loss) or torch.isinf(test_loss)):
                    test_losses.append(test_loss.item())

        if len(test_losses) == 0:
            continue

        train_loss = np.mean(train_losses)
        val_loss = np.mean(test_losses)
        scheduler.step(val_loss)

        if verbose and hasattr(pbar, 'set_postfix'):
            pbar.set_postfix({'train': f'{train_loss:.3f}', 'val': f'{val_loss:.3f}'})

        if val_loss < best_loss:
            best_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= early_stop_patience:
            break

    if verbose and hasattr(pbar, 'close'):
        pbar.close()

    if best_state is not None:
        model.load_state_dict(best_state)
        model = model.to(device)

    return model, best_loss


def interpolate_grid(model, dataset, data_scaler, cov_handler, config,
                     param_output_dir, param_name, selected_cov_names,
                     trend_model=None, use_trend=True, train_values=None,
                     yj_lambda=None):
    """Interpolate over the grid and write GeoTIFF(s). Supports Yeo-Johnson inverse."""
    import rasterio
    from rasterio.transform import from_bounds

    device = config.DEVICE
    model.eval()

    grid_points, grid_covariates, grid_shape = cov_handler.get_grid_covariates_selected(
        config.RESOLUTION, selected_cov_names)

    if grid_points is None:
        tqdm.write("    [warn] failed to build grid")
        return

    rows, cols = grid_shape
    n_grid = len(grid_points)

    if grid_covariates is not None and len(selected_cov_names) > 0:
        if grid_covariates.shape[1] != len(selected_cov_names):
            tqdm.write(f"    [warn] covariate dim mismatch: "
                       f"{grid_covariates.shape[1]} vs {len(selected_cov_names)}")
            return

    mode_str = "regression kriging" if use_trend else "pure ADKN"
    tqdm.write(f"    {mode_str} interpolation ({rows}x{cols}, {n_grid} points)...")

    if use_trend and trend_model is not None and trend_model.is_fitted and grid_covariates is not None:
        tqdm.write("    -> step 1: trend surface (RF)...")
        trend_surface = trend_model.predict(grid_covariates)
    else:
        trend_surface = np.zeros(n_grid)

    tqdm.write("    -> step 2: ADKN prediction...")

    train_data = data_scaler['train']
    known_coods = torch.from_numpy(train_data.values[:, 1:3].astype(np.float32)).to(device)
    known_features = torch.from_numpy(train_data.values[:, 3:].astype(np.float32)).to(device)

    if model.pe_know is None:
        model.cal_pe_know(known_features, known_coods)

    grid_coords_norm = dataset.scaler_coods.transform(grid_points)

    n_features = known_features.shape[1]
    n_covariates = n_features - 1

    if grid_covariates is not None and config.USE_COVARIATES and n_covariates > 0:
        grid_cov_norm = dataset.scaler_features.transform(grid_covariates)
        grid_feats_norm = np.column_stack([grid_cov_norm, np.zeros(n_grid)])
    else:
        grid_feats_norm = np.zeros((n_grid, n_features))

    batch_size = config.GRID_BATCH_SIZE
    adkn_predictions_norm = np.zeros(n_grid)

    with torch.no_grad():
        for i in tqdm(range(0, n_grid, batch_size), desc="    ADKN prediction", leave=False, ncols=80):
            end_idx = min(i + batch_size, n_grid)

            batch_coords = torch.from_numpy(grid_coords_norm[i:end_idx].astype(np.float32)).to(device)
            batch_feats = torch.from_numpy(grid_feats_norm[i:end_idx].astype(np.float32)).to(device)
            batch_pe = model.position_rep_vectorized(batch_coords[:, 0], batch_coords[:, 1], device)

            try:
                output, _ = model(batch_coords, batch_feats, batch_pe, known_coods, known_features)
                adkn_predictions_norm[i:end_idx] = output.cpu().numpy()
            except RuntimeError:
                for j in range(i, end_idx, 1024):
                    sub_end = min(j + 1024, end_idx)
                    sub_coords = torch.from_numpy(grid_coords_norm[j:sub_end].astype(np.float32)).to(device)
                    sub_feats = torch.from_numpy(grid_feats_norm[j:sub_end].astype(np.float32)).to(device)
                    sub_pe = model.position_rep_vectorized(sub_coords[:, 0], sub_coords[:, 1], device)
                    output, _ = model(sub_coords, sub_feats, sub_pe, known_coods, known_features)
                    adkn_predictions_norm[j:sub_end] = output.cpu().numpy()

    adkn_predictions = dataset.scaler_label.inverse_transform(
        adkn_predictions_norm.reshape(-1, 1)).flatten()

    tqdm.write("    -> step 3: combine results...")
    final_predictions_transformed = trend_surface + adkn_predictions

    raster_transformed = final_predictions_transformed.reshape(rows, cols)

    if cov_handler.mask is not None:
        if cov_handler.mask.shape != (rows, cols):
            from scipy.ndimage import zoom
            zoom_factors = (rows / cov_handler.mask.shape[0], cols / cov_handler.mask.shape[1])
            mask_resized = zoom(cov_handler.mask.astype(float), zoom_factors, order=0) > 0.5
        else:
            mask_resized = cov_handler.mask
        raster_transformed[~mask_resized] = config.NODATA

    if config.USE_POST_SMOOTHING:
        tqdm.write(f"    -> step 4: post-smoothing ({config.SMOOTH_METHOD})...")

        if config.SMOOTH_METHOD == 'adaptive':
            raster_transformed = RasterSmoother.adaptive_smooth(
                raster_transformed, sigma=config.SMOOTH_SIGMA,
                preserve_edges=config.SMOOTH_PRESERVE_EDGES, nodata=config.NODATA)
        elif config.SMOOTH_METHOD == 'bilateral':
            raster_transformed = RasterSmoother.bilateral_approximation(
                raster_transformed, sigma_space=config.SMOOTH_SIGMA, nodata=config.NODATA)
        elif config.SMOOTH_METHOD == 'fft':
            raster_transformed = RasterSmoother.remove_stripe_artifacts(
                raster_transformed, nodata=config.NODATA)
        elif config.SMOOTH_METHOD == 'gaussian':
            from scipy.ndimage import gaussian_filter
            mask = raster_transformed != config.NODATA
            raster_data_filled = np.where(mask, raster_transformed, 0)
            raster_transformed = gaussian_filter(raster_data_filled, sigma=config.SMOOTH_SIGMA)
            raster_transformed[~mask] = config.NODATA

    bounds = cov_handler.bounds
    transform = from_bounds(bounds[0], bounds[1], bounds[2], bounds[3], cols, rows)

    if yj_lambda is not None and config.USE_INVERSE_TRANSFORM:
        tqdm.write(f"    -> step 5: Yeo-Johnson inverse (lambda={yj_lambda:.6f})...")
        raster_original = YeoJohnsonTransformer.inverse_transform(
            raster_transformed, yj_lambda, nodata=config.NODATA)

        valid_mask = raster_original != config.NODATA
        valid_data = raster_original[valid_mask]

        if train_values is not None:
            train_original = YeoJohnsonTransformer.inverse_transform(train_values, yj_lambda)
        else:
            train_original = None

        constrained_data = apply_value_constraints(
            valid_data, param_name, config,
            train_values=train_original, is_original_domain=True)
        raster_original[valid_mask] = constrained_data

        output_path_original = os.path.join(param_output_dir, f'{param_name}_Y.tif')
        with rasterio.open(output_path_original, 'w', driver='GTiff', height=rows, width=cols, count=1,
                           dtype='float32', crs=cov_handler.reference_crs or 'EPSG:4326',
                           transform=transform, nodata=config.NODATA) as dst:
            dst.write(raster_original.astype('float32'), 1)
        tqdm.write(f"    [ok] raster (inverse-transformed): {param_name}_Y.tif")

        if config.OUTPUT_BOTH_DOMAINS:
            output_path_transformed = os.path.join(param_output_dir, f'{param_name}_N.tif')
            with rasterio.open(output_path_transformed, 'w', driver='GTiff', height=rows, width=cols, count=1,
                               dtype='float32', crs=cov_handler.reference_crs or 'EPSG:4326',
                               transform=transform, nodata=config.NODATA) as dst:
                dst.write(raster_transformed.astype('float32'), 1)
            tqdm.write(f"    [ok] raster (transformed domain): {param_name}_N.tif")

        return output_path_original
    else:
        output_path = os.path.join(param_output_dir, f'{param_name}.tif')
        with rasterio.open(output_path, 'w', driver='GTiff', height=rows, width=cols, count=1,
                           dtype='float32', crs=cov_handler.reference_crs or 'EPSG:4326',
                           transform=transform, nodata=config.NODATA) as dst:
            dst.write(raster_transformed.astype('float32'), 1)
        tqdm.write(f"    [ok] raster: {param_name}.tif")

        return output_path
