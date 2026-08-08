"""End-to-end pipeline: per-parameter processing and the full run driver.

``process_parameter`` handles one target variable end to end (covariate
selection, optional regression kriging with automatic fallback to pure ADKN,
training, evaluation, optional Yeo-Johnson inverse transform, plots, raster
output, and a saved checkpoint). ``run`` loads the data, optionally runs the
hyperparameter search, iterates over every target, and writes the run summary.
"""

import json
import os
import time
import traceback

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from run.config import Config
from Data.dataset import CovariateHandler, CovariateSelector, DataSet
from model.net import ADKN
from run.hyperopt import ADKNHyperoptimizer, OPTUNA_AVAILABLE
from run.train import interpolate_grid, train_model
from utils.utils import (
    ErrorLogger,
    TrendModel,
    YeoJohnsonTransformer,
    apply_value_constraints,
    calculate_metrics,
    clear_gpu_memory,
    plot_feature_importance,
    plot_overall_performance,
    plot_scatter_with_metrics,
)


def process_parameter(param_name, df_train, df_test, config,
                      cov_handler, cov_selector, error_logger):
    """Process a single target variable. Returns its metrics dict, or None."""
    device = config.DEVICE

    if param_name not in df_train.columns or param_name not in df_test.columns:
        tqdm.write(f"  [warn] {param_name}: column missing, skipping")
        return None

    yj_lambda = YeoJohnsonTransformer.get_lambda(param_name, config)
    if yj_lambda is not None:
        tqdm.write(f"  -> {param_name}: Yeo-Johnson transform detected "
                   f"(lambda={yj_lambda:.6f}); predictions will be inverse-transformed")

    train_targets = df_train[param_name].values
    test_targets = df_test[param_name].values
    train_valid = ~np.isnan(train_targets)
    test_valid = ~np.isnan(test_targets)

    if np.sum(train_valid) < 30 or np.sum(test_valid) < 10:
        tqdm.write(f"  [warn] {param_name}: too few samples, skipping")
        return None

    train_coords = df_train[config.COORD_COLS].values[train_valid]
    test_coords = df_test[config.COORD_COLS].values[test_valid]
    train_targets_valid = train_targets[train_valid]
    test_targets_valid = test_targets[test_valid]

    train_cov_all = cov_handler.sample_at_points(train_coords)
    test_cov_all = cov_handler.sample_at_points(test_coords)

    selection_info = None
    if train_cov_all is not None and config.USE_COVARIATES:
        train_cov, selected_names, selection_info = cov_selector.select(
            train_cov_all, train_targets_valid, cov_handler.covariate_names, param_name)

        if selection_info['method'] != 'none' and selection_info.get('selected_count', 0) > 0:
            top_covs = sorted(selection_info['selected_scores'].items(), key=lambda x: -x[1])[:3]
            top_str = ', '.join([f"{n}({s:.3f})" for n, s in top_covs])
            tqdm.write(f"    RF selection: {selection_info['total_covariates']} -> "
                       f"{selection_info['selected_count']} [{top_str}]")

        if selected_names:
            test_cov = cov_handler.sample_at_points_selected(test_coords, selected_names)
        else:
            test_cov = None
            selected_names = []
    else:
        train_cov = train_cov_all
        test_cov = test_cov_all
        selected_names = cov_handler.covariate_names if train_cov_all is not None else []

    if train_cov is None or len(selected_names) == 0:
        if config.USE_COVARIATES:
            tqdm.write("    [warn] No covariates left after selection; using coordinate-only mode")
        selected_names = []
        train_cov = test_cov = None

    use_regression_kriging = config.USE_REGRESSION_KRIGING
    trend_model = None
    trend_train_r2 = 0
    trend_test_r2 = 0
    trend_cv_score = None

    if use_regression_kriging and train_cov is not None and len(selected_names) > 0:
        if config.VERBOSE_DIAGNOSTICS:
            tqdm.write("    [diag] Fitting trend surface...")
        trend_model = TrendModel(
            model_type=config.TREND_MODEL, n_estimators=config.RF_N_ESTIMATORS,
            max_depth=config.RF_MAX_DEPTH, min_samples_leaf=config.RF_MIN_SAMPLES_LEAF,
            min_samples_split=config.RF_MIN_SAMPLES_SPLIT)
        trend_model.fit(train_cov, train_targets_valid,
                        use_cv=config.USE_CV_FOR_TREND, cv_folds=config.CV_FOLDS)

        diagnostics = trend_model.get_diagnostics()
        trend_train_r2 = diagnostics['train_r2'] or 0
        trend_cv_score = diagnostics['cv_score']

        if test_cov is not None:
            test_trend_pred = trend_model.predict(test_cov)
            trend_test_r2 = calculate_metrics(test_trend_pred, test_targets_valid)['R2']

        if config.VERBOSE_DIAGNOSTICS:
            tqdm.write(f"    [diag] Trend train R2: {trend_train_r2:.3f}")
            if trend_cv_score is not None:
                tqdm.write(f"    [diag] Trend CV R2: {trend_cv_score:.3f} "
                           f"+/- {diagnostics.get('cv_std', 0):.3f}")
            tqdm.write(f"    [diag] Trend test R2: {trend_test_r2:.3f}")
            tqdm.write(f"    [diag] Target std: {np.std(train_targets_valid):.3f}")

        if config.AUTO_SWITCH_TO_ADKN:
            eval_r2 = trend_cv_score if trend_cv_score is not None else trend_train_r2
            if eval_r2 < config.MIN_TREND_R2_TRAIN or trend_test_r2 < config.MIN_TREND_R2_TEST:
                tqdm.write(f"    [warn] Trend R2 too low (CV/Train: {eval_r2:.3f}, "
                           f"Test: {trend_test_r2:.3f})")
                tqdm.write("    -> Switching to pure ADKN mode")
                use_regression_kriging = False
    else:
        use_regression_kriging = False

    if use_regression_kriging:
        mode = 'RK'
        tqdm.write("    Mode: regression kriging (RF trend + ADKN residual)")

        train_trend_pred = trend_model.predict(train_cov)
        test_trend_pred = trend_model.predict(test_cov)
        train_residuals = train_targets_valid - train_trend_pred
        test_residuals = test_targets_valid - test_trend_pred

        if config.VERBOSE_DIAGNOSTICS:
            tqdm.write(f"    [diag] Residual std: train={np.std(train_residuals):.3f}, "
                       f"test={np.std(test_residuals):.3f}")

        train_df = pd.DataFrame(
            np.column_stack([train_coords, train_cov, train_residuals]),
            columns=config.COORD_COLS + selected_names + ['target'])
        test_df = pd.DataFrame(
            np.column_stack([test_coords, test_cov, test_residuals]),
            columns=config.COORD_COLS + selected_names + ['target'])
    else:
        mode = 'ADKN'
        tqdm.write("    Mode: pure ADKN (direct target prediction)")
        test_trend_pred = np.zeros_like(test_targets_valid)

        if train_cov is not None and len(selected_names) > 0:
            train_df = pd.DataFrame(
                np.column_stack([train_coords, train_cov, train_targets_valid]),
                columns=config.COORD_COLS + selected_names + ['target'])
            test_df = pd.DataFrame(
                np.column_stack([test_coords, test_cov, test_targets_valid]),
                columns=config.COORD_COLS + selected_names + ['target'])
        else:
            train_df = pd.DataFrame(
                np.column_stack([train_coords, train_targets_valid]),
                columns=config.COORD_COLS + ['target'])
            test_df = pd.DataFrame(
                np.column_stack([test_coords, test_targets_valid]),
                columns=config.COORD_COLS + ['target'])
            selected_names = []

    dataset = DataSet(train_df, test_df)
    data_scaler = dataset.scaler_data()
    d_input = data_scaler['train'].shape[1] - 3

    tqdm.write("    Training ADKN model...")
    model = ADKN(
        d_input=d_input, d_model=config.D_MODEL, known_num=dataset.train_num,
        d_trend=config.D_TREND, top_k=config.TOP_K, pe_weight=config.PE_WEIGHT,
        kriging_reg=config.KRIGING_REGULARIZATION,
        use_soft_attention=config.USE_SOFT_ATTENTION, soft_temp=config.SOFT_ATTENTION_TEMP,
        use_smooth_pe=config.USE_SMOOTH_PE, pe_smooth_factor=config.PE_SMOOTH_FACTOR)

    model, best_loss = train_model(model, dataset, data_scaler, config, device, param_name,
                                   is_residual=(mode == 'RK'))

    tqdm.write("    Predicting and evaluating...")
    model.eval()
    train_data = data_scaler['train']
    test_data = data_scaler['test']
    known_coods = torch.from_numpy(train_data.values[:, 1:3].astype(np.float32)).to(device)
    known_features = torch.from_numpy(train_data.values[:, 3:].astype(np.float32)).to(device)
    test_loader = DataLoader(test_data.values.astype(np.float32),
                             shuffle=False, batch_size=256, drop_last=False)

    adkn_predictions = []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            idx = batch[:, 0].long()
            input_coods = batch[:, 1:3]
            input_features = batch[:, 3:].clone()
            input_features[:, -1] = 0
            input_pe = model.pe_unknow[idx]
            output, _ = model(input_coods, input_features, input_pe, known_coods, known_features)
            pred_inv = dataset.scaler_label.inverse_transform(
                output.cpu().numpy().reshape(-1, 1)).flatten()
            adkn_predictions.extend(pred_inv.tolist())

    adkn_predictions = np.array(adkn_predictions)
    final_predictions_transformed = test_trend_pred + adkn_predictions
    final_actuals_transformed = test_targets_valid
    metrics_transformed = calculate_metrics(final_predictions_transformed, final_actuals_transformed)

    if yj_lambda is not None and config.USE_INVERSE_TRANSFORM:
        tqdm.write(f"    Inverse-transforming to original domain (lambda={yj_lambda:.6f})...")
        final_predictions_original = YeoJohnsonTransformer.inverse_transform(
            final_predictions_transformed, yj_lambda)
        final_actuals_original = YeoJohnsonTransformer.inverse_transform(
            final_actuals_transformed, yj_lambda)

        train_original = YeoJohnsonTransformer.inverse_transform(train_targets_valid, yj_lambda)
        final_predictions_original = apply_value_constraints(
            final_predictions_original, param_name, config,
            train_values=train_original, is_original_domain=True)

        metrics_original = calculate_metrics(final_predictions_original, final_actuals_original)
        metrics = metrics_original.copy()
        metrics['metrics_transformed'] = metrics_transformed
    else:
        final_predictions_original = None
        final_actuals_original = None
        metrics = metrics_transformed.copy()

    metrics['mode'] = mode
    metrics['trend_train_r2'] = round(trend_train_r2, 3)
    metrics['trend_test_r2'] = round(trend_test_r2, 3)
    metrics['trend_cv_score'] = round(trend_cv_score, 3) if trend_cv_score is not None else None
    metrics['yj_lambda'] = yj_lambda

    if metrics['R2'] < 0:
        tqdm.write(f"    [warn] Negative R2 ({metrics['R2']:.3f}); not suitable for "
                   "spatial interpolation, skipping all outputs")
        del model
        clear_gpu_memory()
        return metrics

    param_output_dir = os.path.join(config.OUTPUT_DIR, param_name)
    os.makedirs(param_output_dir, exist_ok=True)

    if selection_info and selection_info.get('all_scores'):
        plot_feature_importance(selection_info, param_output_dir, param_name,
                                threshold=config.COV_IMPORTANCE_THRESHOLD)

    result_dict = {
        'x': np.round(test_coords[:len(final_predictions_transformed), 0], 3),
        'y': np.round(test_coords[:len(final_predictions_transformed), 1], 3),
        'actual_transformed': np.round(final_actuals_transformed, 4),
        'pred_transformed': np.round(final_predictions_transformed, 4),
    }
    if final_predictions_original is not None:
        result_dict['actual_original'] = np.round(final_actuals_original, 4)
        result_dict['pred_original'] = np.round(final_predictions_original, 4)
        result_dict['error_original'] = np.round(
            final_predictions_original - final_actuals_original, 4)
    pd.DataFrame(result_dict).to_csv(
        os.path.join(param_output_dir, f'{param_name}_predictions.csv'), index=False)

    _write_metrics_file(param_output_dir, param_name, mode, yj_lambda, metrics,
                        metrics_transformed, selected_names, config)

    if final_predictions_original is not None:
        plot_scatter_with_metrics(final_predictions_original, final_actuals_original,
                                  param_output_dir, param_name, mode,
                                  auto_detect_zero=config.SCATTER_AUTO_DETECT_ZERO, file_suffix='_Y')
        plot_scatter_with_metrics(final_predictions_transformed, final_actuals_transformed,
                                  param_output_dir, param_name, mode,
                                  auto_detect_zero=False, file_suffix='_N')
    else:
        plot_scatter_with_metrics(final_predictions_transformed, final_actuals_transformed,
                                  param_output_dir, param_name, mode,
                                  auto_detect_zero=config.SCATTER_AUTO_DETECT_ZERO, file_suffix='')

    try:
        interpolate_grid(
            model=model, dataset=dataset, data_scaler=data_scaler, cov_handler=cov_handler,
            config=config, param_output_dir=param_output_dir, param_name=param_name,
            selected_cov_names=selected_names if selected_names else [],
            trend_model=trend_model if mode == 'RK' else None,
            use_trend=(mode == 'RK'), train_values=train_targets_valid, yj_lambda=yj_lambda)
    except Exception as e:
        tqdm.write(f"    [warn] Raster generation failed: {str(e)[:80]}")
        error_logger.log(param_name, f"Raster generation failed: {e}", traceback.format_exc())

    torch.save({
        'model_state_dict': model.state_dict(),
        'd_input': d_input, 'd_model': config.D_MODEL, 'known_num': dataset.train_num,
        'd_trend': config.D_TREND, 'top_k': config.TOP_K, 'pe_weight': config.PE_WEIGHT,
        'scaler_coods': dataset.scaler_coods, 'scaler_features': dataset.scaler_features,
        'scaler_label': dataset.scaler_label, 'selected_covariates': selected_names,
        'trend_model': trend_model, 'mode': mode, 'metrics': metrics, 'yj_lambda': yj_lambda,
    }, os.path.join(param_output_dir, f'{param_name}_model.pth'))

    del model
    clear_gpu_memory()
    return metrics


def _write_metrics_file(param_output_dir, param_name, mode, yj_lambda, metrics,
                        metrics_transformed, selected_names, config):
    """Write the per-parameter human-readable metrics report."""
    with open(os.path.join(param_output_dir, f'{param_name}_metrics.txt'), 'w', encoding='utf-8') as f:
        f.write(f"Metrics for {param_name}\n{'=' * 60}\n\n")
        f.write(f"Mode: {mode}\n")
        if mode == 'RK':
            f.write("  - Regression kriging (RF trend + ADKN residual)\n\n")
        else:
            f.write("  - Pure ADKN (direct target prediction)\n\n")

        if yj_lambda is not None:
            f.write(f"Transform: Yeo-Johnson (lambda={yj_lambda:.6f})\n")
            f.write("Predictions inverse-transformed to the original domain.\n\n")
            f.write("[Original domain] (inverse-transformed, _Y files):\n")
            for key in ('R2', 'RMSE', 'MAE', 'BIAS', 'N'):
                f.write(f"  {key}: {metrics[key]:.3f}\n" if key != 'N'
                        else f"  {key}: {metrics[key]}\n")
            f.write("\n[Transformed domain] (before inverse, _N files):\n")
            for key in ('R2', 'RMSE', 'MAE', 'BIAS'):
                f.write(f"  {key}: {metrics_transformed[key]:.3f}\n")
            f.write("\n")
        else:
            f.write("Transform: none\n\n")
            f.write("Results:\n")
            for key in ('R2', 'RMSE', 'MAE', 'BIAS', 'N'):
                f.write(f"  {key}: {metrics[key]:.3f}\n" if key != 'N'
                        else f"  {key}: {metrics[key]}\n")
            f.write("\n")

        if mode == 'RK':
            f.write("Trend diagnostics:\n")
            f.write(f"  Train R2: {metrics['trend_train_r2']:.3f}\n")
            if metrics['trend_cv_score'] is not None:
                f.write(f"  CV R2: {metrics['trend_cv_score']:.3f}\n")
            f.write(f"  Test R2: {metrics['trend_test_r2']:.3f}\n\n")

        f.write(f"Covariates used: {len(selected_names)}\n")
        for name in selected_names:
            f.write(f"  - {name}\n")

        f.write("\nADKN hyperparameters:\n")
        f.write(f"  D_MODEL: {config.D_MODEL}\n")
        f.write(f"  D_TREND: {config.D_TREND}\n")
        f.write(f"  TOP_K: {config.TOP_K}\n")
        f.write(f"  PE_WEIGHT: {config.PE_WEIGHT}\n")
        f.write(f"  LEARNING_RATE: {config.LEARNING_RATE}\n")
        f.write(f"  SOFT_ATTENTION_TEMP: {config.SOFT_ATTENTION_TEMP}\n")


def _resolve_target_cols(df_train, config):
    if config.TARGET_COLS is not None:
        return config.TARGET_COLS
    exclude = set(config.EXCLUDE_COLS)
    return [col for col in df_train.columns
            if col not in exclude and
            df_train[col].dtype in ['float64', 'float32', 'int64', 'int32']]


def run(config=Config):
    """Run the full ADKN pipeline over every target variable."""
    _print_run_header(config)

    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    np.random.seed(config.SEED)
    torch.manual_seed(config.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.SEED)

    error_logger = ErrorLogger(config.OUTPUT_DIR)

    print(f"\nLoading training set: {config.TRAIN_CSV}")
    df_train = pd.read_csv(config.TRAIN_CSV)
    print(f"Loading test set: {config.TEST_CSV}")
    df_test = pd.read_csv(config.TEST_CSV)
    print(f"Train: {df_train.shape}, Test: {df_test.shape}")

    target_cols = _resolve_target_cols(df_train, config)
    print(f"Number of target parameters: {len(target_cols)}")

    cov_handler = CovariateHandler(config.COVARIATES_DIR, config.BOUNDARY_SHP)
    print("\nLoading covariates...")
    cov_handler.load_covariates()
    cov_handler.load_boundary_mask(config.RESOLUTION)

    cov_selector = CovariateSelector(
        method=config.COV_SELECTION_METHOD, threshold=config.COV_IMPORTANCE_THRESHOLD,
        max_num=config.COV_MAX_NUM, min_num=config.COV_MIN_NUM,
        rf_n_estimators=config.RF_N_ESTIMATORS, rf_max_depth=config.RF_MAX_DEPTH,
        rf_min_samples_leaf=config.RF_MIN_SAMPLES_LEAF)

    if config.HYPEROPT_ENABLED and OPTUNA_AVAILABLE:
        optimizer = ADKNHyperoptimizer(config, df_train, df_test, cov_handler, cov_selector)
        best_params = optimizer.optimize()
        if best_params:
            optimizer.save_results(config.OUTPUT_DIR)
            if config.HYPEROPT_USE_OPTIMIZED:
                _apply_best_params(config, best_params)
    elif config.HYPEROPT_ENABLED and not OPTUNA_AVAILABLE:
        print("\n[warn] Optuna not installed; skipping optimization, using default parameters")

    all_results = {}
    print(f"\nProcessing {len(target_cols)} parameters...")
    print("=" * 70)

    pbar = tqdm(target_cols, desc="Overall", ncols=100)
    start_time = time.time()
    for param_name in pbar:
        pbar.set_description(f"Processing: {param_name[:15]:<15}")
        try:
            metrics = process_parameter(param_name, df_train, df_test, config,
                                        cov_handler, cov_selector, error_logger)
            if metrics:
                all_results[param_name] = metrics
                r2_str = (f"{metrics['R2']:.3f}" if metrics['R2'] >= 0
                          else f"{metrics['R2']:.3f}(!)")
                pbar.set_postfix({'ok': len(all_results), 'R2': r2_str,
                                  'mode': metrics.get('mode', '?')})
        except Exception as e:
            tqdm.write(f"  [fail] {param_name}: {str(e)[:50]}")
            error_logger.log(param_name, str(e), traceback.format_exc())
        finally:
            clear_gpu_memory()
    pbar.close()
    total_time = time.time() - start_time

    if config.COV_SAVE_SELECTION_REPORT:
        cov_selector.save_report(config.OUTPUT_DIR)
    plot_overall_performance(all_results, config.OUTPUT_DIR)

    _write_summary(all_results, target_cols, total_time, config)
    print(f"\nResults saved to: {config.OUTPUT_DIR}")
    print(f"Error log: {os.path.join(config.OUTPUT_DIR, 'errors.log')}")
    print("Done.")
    return all_results


def _apply_best_params(config, best_params):
    print("\nApplying best hyperparameters...")
    config.D_MODEL = best_params.get('D_MODEL', config.D_MODEL)
    config.D_TREND = best_params.get('D_TREND', config.D_TREND)
    config.TOP_K = best_params.get('TOP_K', config.TOP_K)
    config.PE_WEIGHT = best_params.get('PE_WEIGHT', config.PE_WEIGHT)
    config.LEARNING_RATE = best_params.get('LEARNING_RATE', config.LEARNING_RATE)
    config.SOFT_ATTENTION_TEMP = best_params.get('SOFT_ATTENTION_TEMP', config.SOFT_ATTENTION_TEMP)
    print(f"  D_MODEL: {config.D_MODEL}")
    print(f"  D_TREND: {config.D_TREND}")
    print(f"  TOP_K: {config.TOP_K}")
    print(f"  PE_WEIGHT: {config.PE_WEIGHT:.4f}")
    print(f"  LEARNING_RATE: {config.LEARNING_RATE:.6f}")
    print(f"  SOFT_ATTENTION_TEMP: {config.SOFT_ATTENTION_TEMP:.4f}")


def _print_run_header(config):
    print("=" * 70)
    print("ADKN - spatial interpolation")
    print("=" * 70)
    print(f"Device: {config.DEVICE}")
    print(f"Regression kriging: {'on' if config.USE_REGRESSION_KRIGING else 'off'}")
    print(f"Soft attention: {'on' if config.USE_SOFT_ATTENTION else 'off'} "
          f"(temp={config.SOFT_ATTENTION_TEMP})")
    print(f"Smooth positional encoding: {'on' if config.USE_SMOOTH_PE else 'off'}")
    print(f"Post-smoothing: {'on' if config.USE_POST_SMOOTHING else 'off'} "
          f"(method={config.SMOOTH_METHOD})")
    print(f"Inverse Yeo-Johnson: {'on' if config.USE_INVERSE_TRANSFORM else 'off'}")
    print(f"Hyperparameter optimization: {'on' if config.HYPEROPT_ENABLED else 'off'}")
    print(f"Current ADKN params: D_MODEL={config.D_MODEL}, D_TREND={config.D_TREND}, "
          f"TOP_K={config.TOP_K}, PE_WEIGHT={config.PE_WEIGHT}")


def _write_summary(all_results, target_cols, total_time, config):
    print("\n" + "=" * 70)
    print("Summary")
    print("=" * 70)
    print(f"Elapsed: {total_time / 60:.1f} min | Succeeded: {len(all_results)}/{len(target_cols)}")

    rk_count = sum(1 for m in all_results.values() if m.get('mode') == 'RK')
    adkn_count = sum(1 for m in all_results.values() if m.get('mode') == 'ADKN')
    negative_r2 = sum(1 for m in all_results.values() if m['R2'] < 0)
    positive_r2 = sum(1 for m in all_results.values() if m['R2'] >= 0)
    yj_count = sum(1 for m in all_results.values() if m.get('yj_lambda') is not None)

    print("\nFinal hyperparameters:")
    print(f"  D_MODEL: {config.D_MODEL}")
    print(f"  D_TREND: {config.D_TREND}")
    print(f"  TOP_K: {config.TOP_K}")
    print(f"  PE_WEIGHT: {config.PE_WEIGHT}")
    print(f"  LEARNING_RATE: {config.LEARNING_RATE}")

    print("\nMode counts:")
    print(f"  Regression kriging (RK): {rk_count}")
    print(f"  Pure ADKN: {adkn_count}")
    print(f"  Yeo-Johnson inverse: {yj_count}")
    print("\nRaster generation:")
    print(f"  Written (R2>=0): {positive_r2}")
    print(f"  Skipped (R2<0): {negative_r2}")

    sorted_results = sorted(all_results.items(), key=lambda x: x[1]['R2'], reverse=True)
    print(f"\n{'param':<15} {'mode':<6} {'R2':<8} {'RMSE':<10} {'lambda':<12} {'raster':<6}")
    print("-" * 65)
    for name, m in sorted_results[:20]:
        yj_lambda = m.get('yj_lambda')
        lambda_str = f"{yj_lambda:.4f}" if yj_lambda is not None else "-"
        raster = "yes" if m['R2'] >= 0 else "no"
        print(f"{name:<15} {m.get('mode', '?'):<6} {m['R2']:<8.3f} "
              f"{m['RMSE']:<10.3f} {lambda_str:<12} {raster:<6}")

    if all_results:
        r2s = [m['R2'] for m in all_results.values()]
        positive = [r for r in r2s if r >= 0]
        print("\nR2 statistics:")
        print(f"  All: mean={np.mean(r2s):.3f}, max={np.max(r2s):.3f}, min={np.min(r2s):.3f}")
        if positive:
            print(f"  Positive: mean={np.mean(positive):.3f}, count={len(positive)}")

    with open(os.path.join(config.OUTPUT_DIR, "summary.txt"), 'w', encoding='utf-8') as f:
        f.write("ADKN run summary\n")
        f.write("=" * 70 + "\n\n")
        f.write(f"Hyperparameter optimization: {'on' if config.HYPEROPT_ENABLED else 'off'}\n")
        f.write(f"Inverse Yeo-Johnson: {'on' if config.USE_INVERSE_TRANSFORM else 'off'}\n")
        f.write(f"Final hyperparameters: D_MODEL={config.D_MODEL}, D_TREND={config.D_TREND}, "
                f"TOP_K={config.TOP_K}, PE_WEIGHT={config.PE_WEIGHT:.4f}\n")
        f.write(f"LEARNING_RATE={config.LEARNING_RATE:.6f}, "
                f"SOFT_ATTENTION_TEMP={config.SOFT_ATTENTION_TEMP:.4f}\n\n")
        f.write("File naming:\n")
        f.write("  - <param>_Y.tif/png : after inverse transform (original domain)\n")
        f.write("  - <param>_N.tif/png : before inverse transform (transformed domain)\n")
        f.write("  - <param>.tif/png   : untransformed variables\n\n")
        f.write(f"Mode counts: RK={rk_count}, ADKN={adkn_count}\n")
        f.write(f"Yeo-Johnson inverse parameters: {yj_count}\n")
        f.write(f"Raster generation: written={positive_r2}, skipped(R2<0)={negative_r2}\n\n")
        f.write(f"{'param':<15}\t{'mode':<6}\t{'R2':<8}\t{'RMSE':<10}\t{'lambda':<12}\t{'raster':<8}\n")
        f.write("-" * 70 + "\n")
        for name, m in sorted_results:
            yj_lambda = m.get('yj_lambda')
            lambda_str = f"{yj_lambda:.6f}" if yj_lambda is not None else "-"
            raster = "written" if m['R2'] >= 0 else "skipped"
            f.write(f"{name:<15}\t{m.get('mode', '?'):<6}\t{m['R2']:.3f}\t"
                    f"{m['RMSE']:.3f}\t{lambda_str:<12}\t{raster}\n")

    if config.YEOJOHNSON_LAMBDAS:
        with open(os.path.join(config.OUTPUT_DIR, "yeojohnson_lambdas.json"), 'w', encoding='utf-8') as f:
            json.dump(config.YEOJOHNSON_LAMBDAS, f, indent=2)
        print("\nYeo-Johnson lambdas saved to: yeojohnson_lambdas.json")
