"""TPE-based hyperparameter optimization for ADKN (via Optuna).

The optimizer samples from ``Config.HYPEROPT_SEARCH_SPACE``, trains a short
ADKN run per trial on a few target variables, and maximizes the chosen metric.
On completion it writes ``hyperopt_results.json``, ``optimal_config.py``,
``hyperopt_history.csv``, and an optimization-curve figure.
"""

import json
import os

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from Data.dataset import DataSet
from model.net import ADKN
from run.train import train_model
from utils.utils import calculate_metrics, clear_gpu_memory, plot_hyperopt_curve

try:
    import optuna
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False


class ADKNHyperoptimizer:
    """Runs the TPE search and applies/saves the selected configuration."""

    def __init__(self, config, df_train, df_test, cov_handler, cov_selector):
        self.config = config
        self.df_train = df_train
        self.df_test = df_test
        self.cov_handler = cov_handler
        self.cov_selector = cov_selector
        self.device = config.DEVICE

        self.best_params = None
        self.best_score = -np.inf
        self.optimization_history = []

    def _sample_hyperparams(self, trial):
        params = {}
        for param_name, space in self.config.HYPEROPT_SEARCH_SPACE.items():
            if space['type'] == 'categorical':
                params[param_name] = trial.suggest_categorical(param_name, space['choices'])
            elif space['type'] == 'int':
                params[param_name] = trial.suggest_int(
                    param_name, space['low'], space['high'], step=space.get('step', 1))
            elif space['type'] == 'float':
                params[param_name] = trial.suggest_float(
                    param_name, space['low'], space['high'], step=space.get('step', None))
            elif space['type'] == 'loguniform':
                params[param_name] = trial.suggest_float(
                    param_name, space['low'], space['high'], log=True)

        if 'D_MODEL' in params:
            params['D_MODEL'] = max(16, (params['D_MODEL'] // 4) * 4)
        return params

    def _prepare_data(self, param_name):
        train_targets = self.df_train[param_name].values
        test_targets = self.df_test[param_name].values

        train_valid = ~np.isnan(train_targets)
        test_valid = ~np.isnan(test_targets)
        if np.sum(train_valid) < 30 or np.sum(test_valid) < 10:
            return None

        train_coords = self.df_train[self.config.COORD_COLS].values[train_valid]
        test_coords = self.df_test[self.config.COORD_COLS].values[test_valid]
        train_targets_valid = train_targets[train_valid]
        test_targets_valid = test_targets[test_valid]

        train_cov_all = self.cov_handler.sample_at_points(train_coords)

        if train_cov_all is not None and self.config.USE_COVARIATES:
            train_cov, selected_names, _ = self.cov_selector.select(
                train_cov_all, train_targets_valid, self.cov_handler.covariate_names, param_name)
            test_cov = (self.cov_handler.sample_at_points_selected(test_coords, selected_names)
                        if selected_names else None)
            if not selected_names:
                selected_names = []
        else:
            train_cov = test_cov = None
            selected_names = []

        return {
            'train_coords': train_coords, 'test_coords': test_coords,
            'train_targets': train_targets_valid, 'test_targets': test_targets_valid,
            'train_cov': train_cov, 'test_cov': test_cov, 'selected_names': selected_names,
        }

    def _train_and_evaluate(self, params, data_dict):
        train_coords = data_dict['train_coords']
        test_coords = data_dict['test_coords']
        train_targets = data_dict['train_targets']
        test_targets = data_dict['test_targets']
        train_cov = data_dict['train_cov']
        test_cov = data_dict['test_cov']
        selected_names = data_dict['selected_names']

        if train_cov is not None and len(selected_names) > 0:
            train_df = pd.DataFrame(
                np.column_stack([train_coords, train_cov, train_targets]),
                columns=self.config.COORD_COLS + selected_names + ['target'])
            test_df = pd.DataFrame(
                np.column_stack([test_coords, test_cov, test_targets]),
                columns=self.config.COORD_COLS + selected_names + ['target'])
        else:
            train_df = pd.DataFrame(
                np.column_stack([train_coords, train_targets]),
                columns=self.config.COORD_COLS + ['target'])
            test_df = pd.DataFrame(
                np.column_stack([test_coords, test_targets]),
                columns=self.config.COORD_COLS + ['target'])

        dataset = DataSet(train_df, test_df)
        data_scaler = dataset.scaler_data()
        d_input = data_scaler['train'].shape[1] - 3

        model = ADKN(
            d_input=d_input, d_model=params['D_MODEL'], known_num=dataset.train_num,
            d_trend=params['D_TREND'], top_k=params['TOP_K'], pe_weight=params['PE_WEIGHT'],
            kriging_reg=self.config.KRIGING_REGULARIZATION,
            use_soft_attention=self.config.USE_SOFT_ATTENTION,
            soft_temp=params.get('SOFT_ATTENTION_TEMP', 0.1),
            use_smooth_pe=self.config.USE_SMOOTH_PE,
            pe_smooth_factor=self.config.PE_SMOOTH_FACTOR,
        ).to(self.device)

        model, _ = train_model(
            model, dataset, data_scaler, self.config, self.device, 'hyperopt',
            is_residual=False, epochs=self.config.HYPEROPT_EPOCHS,
            early_stop_patience=self.config.HYPEROPT_EARLY_STOP,
            learning_rate=params.get('LEARNING_RATE', self.config.LEARNING_RATE),
            verbose=False)

        model.eval()
        train_data = data_scaler['train']
        test_data = data_scaler['test']
        known_coods = torch.from_numpy(train_data.values[:, 1:3].astype(np.float32)).to(self.device)
        known_features = torch.from_numpy(train_data.values[:, 3:].astype(np.float32)).to(self.device)
        test_loader = DataLoader(test_data.values.astype(np.float32),
                                 shuffle=False, batch_size=256, drop_last=False)

        predictions = []
        with torch.no_grad():
            for batch in test_loader:
                batch = batch.to(self.device)
                idx = batch[:, 0].long()
                input_coods = batch[:, 1:3]
                input_features = batch[:, 3:].clone()
                input_features[:, -1] = 0
                input_pe = model.pe_unknow[idx]
                output, _ = model(input_coods, input_features, input_pe, known_coods, known_features)
                pred_inv = dataset.scaler_label.inverse_transform(
                    output.cpu().numpy().reshape(-1, 1)).flatten()
                predictions.extend(pred_inv.tolist())

        metrics = calculate_metrics(np.array(predictions), test_targets)
        del model
        clear_gpu_memory()
        return metrics

    def _objective(self, trial, target_params):
        params = self._sample_hyperparams(trial)

        scores = []
        for param_name in target_params:
            data_dict = self._prepare_data(param_name)
            if data_dict is None:
                continue
            try:
                metrics = self._train_and_evaluate(params, data_dict)
                if self.config.HYPEROPT_METRIC == 'R2':
                    score = metrics['R2']
                elif self.config.HYPEROPT_METRIC == 'RMSE':
                    score = -metrics['RMSE']
                elif self.config.HYPEROPT_METRIC == 'MAE':
                    score = -metrics['MAE']
                else:
                    score = metrics['R2']
                if score > -900:
                    scores.append(score)
            except Exception:
                continue

        if not scores:
            return -999

        avg_score = np.mean(scores)
        self.optimization_history.append(
            {'trial': trial.number, 'params': params.copy(), 'score': avg_score})
        return avg_score

    def optimize(self, target_params=None):
        if not OPTUNA_AVAILABLE:
            print("Optuna is not installed; cannot run hyperparameter optimization.")
            return None

        if target_params is None:
            if self.config.HYPEROPT_TARGET_PARAMS is not None:
                target_params = self.config.HYPEROPT_TARGET_PARAMS
            else:
                exclude = set(self.config.EXCLUDE_COLS)
                all_params = [col for col in self.df_train.columns
                              if col not in exclude and
                              self.df_train[col].dtype in ['float64', 'float32', 'int64', 'int32']]
                target_params = all_params[:3]

        print(f"\n{'=' * 70}")
        print("Hyperparameter optimization")
        print(f"{'=' * 70}")
        print(f"Target parameters: {target_params}")
        print(f"Metric: {self.config.HYPEROPT_METRIC}")
        print(f"Trials: {self.config.HYPEROPT_N_TRIALS}")
        print(f"Epochs per trial: {self.config.HYPEROPT_EPOCHS}")
        print(f"Device: {self.device}")

        sampler = TPESampler(seed=self.config.SEED)
        study = optuna.create_study(direction='maximize', sampler=sampler)
        pbar = tqdm(total=self.config.HYPEROPT_N_TRIALS, desc="Optimization", ncols=100)

        def callback(study, trial):
            pbar.update(1)
            if trial.value is not None and trial.value > -900:
                pbar.set_postfix({'best': f'{study.best_value:.4f}',
                                  'current': f'{trial.value:.4f}'})

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        study.optimize(
            lambda trial: self._objective(trial, target_params),
            n_trials=self.config.HYPEROPT_N_TRIALS,
            timeout=self.config.HYPEROPT_TIMEOUT,
            callbacks=[callback], show_progress_bar=False)
        pbar.close()

        self.best_params = study.best_params
        self.best_score = study.best_value
        if 'D_MODEL' in self.best_params:
            self.best_params['D_MODEL'] = (self.best_params['D_MODEL'] // 4) * 4

        print(f"\n{'=' * 70}")
        print("Optimization result")
        print(f"{'=' * 70}")
        print(f"Best {self.config.HYPEROPT_METRIC}: {self.best_score:.4f}")
        print("\nBest hyperparameters:")
        for name, value in self.best_params.items():
            if isinstance(value, float):
                print(f"  {name}: {value:.6f}")
            else:
                print(f"  {name}: {value}")

        return self.best_params

    def save_results(self, output_dir):
        os.makedirs(output_dir, exist_ok=True)

        results = {
            'best_params': self.best_params,
            'best_score': self.best_score,
            'metric': self.config.HYPEROPT_METRIC,
            'n_trials': self.config.HYPEROPT_N_TRIALS,
            'optimization_history': self.optimization_history,
        }
        with open(os.path.join(output_dir, 'hyperopt_results.json'), 'w') as f:
            json.dump(results, f, indent=2, default=str)

        with open(os.path.join(output_dir, 'optimal_config.py'), 'w') as f:
            f.write("# Hyperparameter optimization result\n")
            f.write(f"# Best {self.config.HYPEROPT_METRIC}: {self.best_score:.4f}\n\n")
            f.write("# Copy the following fields into the Config class:\n")
            for name, value in self.best_params.items():
                if isinstance(value, float):
                    f.write(f"{name} = {value:.6f}\n")
                else:
                    f.write(f"{name} = {value}\n")

        pd.DataFrame(self.optimization_history).to_csv(
            os.path.join(output_dir, 'hyperopt_history.csv'), index=False)
        plot_hyperopt_curve(self.optimization_history, output_dir, self.config.HYPEROPT_METRIC)

        print(f"\nOptimization results saved to: {output_dir}")
