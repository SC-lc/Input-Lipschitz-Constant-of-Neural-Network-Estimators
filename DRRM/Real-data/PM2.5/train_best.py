"""Train DRRM for PM2.5 dataset."""
import os

os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / 'data'
DEFAULT_RESULTS_DIR = BASE_DIR
FEATURE_COLUMNS = ['so2', 'no2', 'o3', 'co', 'WSPM', 'humi', 'dewp', 'pres']
SPLIT_SEED = 123
# Retain the original filename token. All eligible observations in a group are used.
FILE_M_LABEL = 20
N_VALUES = [1, 2, 3, 5, 8, 13, 21, 34, 47, 61]
NET_CONFIGS = [
    {'net_id': 0, 'hidden_width': 50, 'depth': 2},
    {'net_id': 1, 'hidden_width': 100, 'depth': 3},
    {'net_id': 2, 'hidden_width': 200, 'depth': 4},
    {'net_id': 3, 'hidden_width': 400, 'depth': 5},
    {'net_id': 4, 'hidden_width': 600, 'depth': 6},
    {'net_id': 5, 'hidden_width': 800, 'depth': 6},
]
SAVED_DEPTH = 5
SAVED_WIDTH = 400


def configure_determinism(seed):
    """Seed training and require deterministic operations instead of ignoring errors."""
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def resolve_device(value='auto'):
    if value == 'auto':
        return torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    return torch.device(value)


def runtime_info(device):
    device = torch.device(device)
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch': str(torch.__version__), 'numpy': str(np.__version__),
        'pandas': str(pd.__version__), 'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(), 'device': str(device),
        'device_name': (torch.cuda.get_device_name(device)
                        if device.type == 'cuda' else platform.processor()),
        'torch_threads': torch.get_num_threads(),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'tf32': False,
    }


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_state_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}\n'.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def checkpoint_path(results_dir, n_train, m_train, repeat, net_id):
    return (Path(results_dir) / 'checkpoint'
            / f'n{n_train}m{m_train}s{repeat}_net{net_id}_best.pt')


def read_pm25(data_dir):
    """Filter the original CSV and apply the fixed PM2.5 episode split."""
    source = Path(data_dir) / 'data_eps1.csv'
    frame = pd.read_csv(source)
    columns = ['id_eps', 'hour_eps', 'pm25'] + FEATURE_COLUMNS
    frame = frame.loc[frame['hour_eps'] <= 48, columns].dropna().copy()
    if not np.isfinite(frame.to_numpy(dtype=np.float64)).all() or (frame['pm25'] <= 0).any():
        raise ValueError('Expected finite measurements and strictly positive pm25.')
    frame['pm25'] = np.log(frame['pm25'])

    # Shuffle the original 94 IDs, including those with no complete records.
    # Removing empty IDs before shuffling would change the original split.
    ids = list(range(1, 95))
    random.Random(SPLIT_SEED).shuffle(ids)
    i = math.ceil(0.64 * len(ids))
    j = math.ceil(0.84 * len(ids))
    pools = {
        'train': frame[frame['id_eps'].isin(ids[:i])],
        'valid': frame[frame['id_eps'].isin(ids[j:])],
        'test': frame[frame['id_eps'].isin(ids[i:j])],
    }
    if any(part.empty for part in pools.values()):
        raise ValueError('The PM2.5 split must have nonempty training, validation and test sets.')
    info = {'file': source.name, 'sha256': file_sha256(source), 'split_seed': SPLIT_SEED,
            'eligible_rows': len(frame), 'eligible_groups': int(frame['id_eps'].nunique()),
            'available_train_groups': int(pools['train']['id_eps'].nunique())}
    return pools, info, frame[FEATURE_COLUMNS].agg(['min', 'max'])


def prepare_run(dataset, n_requested, repeat, scaling='original'):
    """Draw episodes once for all architectures and keep all their eligible rows."""
    pools, info, full_limits = dataset
    available = pools['train']['id_eps'].unique().tolist()
    n_used = min(n_requested, len(available))
    if n_used < 1:
        raise ValueError('The requested number of episodes must be positive.')
    if n_used < n_requested:
        warnings.warn(f'n={n_requested} requested, but the PM2.5 training pool has '
                      f'{n_used} eligible groups. Use n_train in the CSV for plotting.')
    subsample_seed = SPLIT_SEED + repeat
    selected = random.Random(subsample_seed).sample(available, n_used)
    parts = dict(pools)
    parts['train'] = pools['train'][pools['train']['id_eps'].isin(selected)]

    if scaling == 'train':
        limits = parts['train'][FEATURE_COLUMNS].agg(['min', 'max'])
    elif scaling == 'original':
        limits = full_limits
    else:
        raise ValueError("scaling must be 'original' or 'train'.")
    low = limits.loc['min'].to_numpy(dtype=np.float64)
    high = limits.loc['max'].to_numpy(dtype=np.float64)
    if np.any(high <= low):
        raise ValueError('At least one PM2.5 input feature is constant in the scaling set.')

    arrays = {}
    for key, part in parts.items():
        raw = part[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
        # Use the same transform on each split. Never clip held-out observations.
        x = ((raw - low) / (high - low) - 0.5) * 2.0
        y = part['pm25'].to_numpy(dtype=np.float32)
        arrays[key] = (x.astype(np.float32), y)
    counts = parts['train'].groupby('id_eps').size()
    details = {
        'source': info, 'n_requested': int(n_requested), 'n_train': int(n_used),
        'subsample_seed': int(subsample_seed),
        'group_ids': {k: [int(v) for v in part['id_eps'].unique()] for k, part in parts.items()},
        'rows': {k: len(part) for k, part in parts.items()},
        'observations_per_group': {str(k): int(v) for k, v in counts.items()},
        'sampling': 'Use all complete observations with hour_eps <= 48 in each selected episode.',
        'scaling': scaling, 'feature_min': low.tolist(), 'feature_max': high.tolist(),
    }
    return arrays, details


class ReLUNet(nn.Module):
    """Depth counts linear layers, so depth=5 means four ReLU hidden layers."""

    def __init__(self, input_dim=len(FEATURE_COLUMNS), hidden_width=400, output_dim=1, depth=5):
        super().__init__()
        layers = []
        for index in range(depth - 1):
            layers.extend([
                nn.Linear(input_dim if index == 0 else hidden_width, hidden_width),
                nn.ReLU(),
            ])
        layers.append(nn.Linear(hidden_width, output_dim))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def compute_spectral_upper_bound(model):
    """Return the spectral product and its factors for this affine/ReLU network."""
    norms = [torch.linalg.svdvals(layer.weight.detach().cpu().double())[0].item()
             for layer in model.net if isinstance(layer, nn.Linear)]
    return float(math.prod(norms)), norms


@torch.no_grad()
def evaluate_mse(model, x, y, device, batch_size=1024):
    """Weight every observation equally, including a shorter final batch."""
    model.eval()
    squared_error = 0.0
    for start in range(0, len(x), batch_size):
        inputs = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32,
                                 device=device)
        targets = torch.as_tensor(y[start:start + batch_size], dtype=torch.float32,
                                  device=device)
        prediction = model(inputs).reshape(-1)
        squared_error += (prediction.double() - targets.double()).square().sum().item()
    return squared_error / len(x)


def training_hyperparameters(total_samples):
    """Preserve the original batch-size and learning-rate schedule."""
    if total_samples < 128:
        return min(total_samples, 32), 0.0005
    if total_samples < 1024:
        return 64, 0.0005
    if total_samples < 4096:
        return 128, 0.001
    if total_samples < 8192:
        return 256, 0.001
    if total_samples < 16384:
        return 512, 0.002
    return 1024, 0.002


def fit_model(x_train, y_train, x_valid, y_valid, model_config, training_seed,
              epochs=200, patience=10, batch_size=64, learning_rate=0.0005,
              device='cpu'):
    """Return the best validation state; training and test metrics are not evaluated here."""
    if epochs < 1 or patience < 1:
        raise ValueError('epochs and patience must be positive.')
    configure_determinism(training_seed)
    device = torch.device(device)
    model = ReLUNet(**model_config).to(device)
    generator = torch.Generator(device='cpu').manual_seed(int(training_seed))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=batch_size, shuffle=True, num_workers=0, generator=generator
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=learning_rate, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0.0, amsgrad=False, foreach=False
    )
    history, best_state = [], None
    best_loss, best_epoch, stale_epochs = math.inf, 0, 0

    for epoch in range(1, epochs + 1):
        model.train()
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(inputs).reshape(-1), targets)
            loss.backward()
            optimizer.step()

        validation_loss = evaluate_mse(model, x_valid, y_valid, device)
        if not math.isfinite(validation_loss):
            raise ValueError('Validation MSE is not finite; no result will be fabricated.')
        history.append(validation_loss)
        if validation_loss < best_loss:
            best_loss, best_epoch, stale_epochs = validation_loss, epoch, 0
            # Clone tensors: state_dict() alone would keep references to live weights.
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state, strict=True)
    model.eval()
    return model, best_epoch, history


def load_best_model(path):
    """Restore the saved selected state without fitting or changing its parameters."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['model_source'] != 'minimum_validation_loss':
        raise ValueError('Expected a minimum-validation-loss checkpoint from the training script.')
    state = checkpoint['model_state_dict']
    if model_state_sha256(state) != checkpoint['model_state_sha256']:
        raise ValueError('Model parameters do not match the saved fingerprint.')
    model = ReLUNet(**checkpoint['model_config'])
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False), checkpoint


@torch.no_grad()
def raw_input_bound(model, spectral_norms, split):
    """Fold min-max scaling into the first weight matrix for the raw-input bound."""
    span = np.subtract(split['feature_max'], split['feature_min'])
    scale = torch.from_numpy(2.0 / span)
    first = model.net[0].weight.detach().cpu().double()
    first_norm = torch.linalg.svdvals(first * scale)[0].item()
    return first_norm * math.prod(spectral_norms[1:])


def run_experiment(n_train, repeat, dataset, results_dir=DEFAULT_RESULTS_DIR,
                   net_configs=None, epochs=200, patience=10, device='auto', scaling='original'):
    """Fit every architecture on the same PM2.5 subsample with the Case 1 trainer."""
    device = resolve_device(device)
    results_dir = Path(results_dir)
    net_configs = NET_CONFIGS if net_configs is None else net_configs
    requested_n = int(n_train)
    data, split = prepare_run(dataset, requested_n, repeat, scaling)
    n_train = split['n_train']
    measurements = list(split['observations_per_group'].values())
    # The number of repeated measurements varies by episode.
    train_rows = len(data['train'][0])
    training_seed = ((int(repeat) + 50) * 20000331) % 2**31
    batch_size, learning_rate = training_hyperparameters(train_rows)
    records = []

    for config in net_configs:
        model_config = {
            'input_dim': len(FEATURE_COLUMNS), 'hidden_width': int(config['hidden_width']),
            'output_dim': 1, 'depth': int(config['depth']),
        }
        model, best_epoch, history = fit_model(
            *data['train'], *data['valid'], model_config, training_seed,
            epochs, patience, batch_size, learning_rate, device
        )
        # All reported losses and the bound use the restored validation winner.
        metrics = {f'{key}_loss': evaluate_mse(model, *data[key], device)
                   for key in ('train', 'valid', 'test')}
        upper_bound, spectral_norms = compute_spectral_upper_bound(model)
        metrics['lipschitz_upper'] = upper_bound
        raw_bound = raw_input_bound(model, spectral_norms, split)
        metrics['lipschitz_raw_input'] = raw_bound
        state_hash = model_state_sha256(model.state_dict())
        save_weights = (model_config['depth'] == SAVED_DEPTH
                        and model_config['hidden_width'] == SAVED_WIDTH)
        if save_weights:
            path = checkpoint_path(results_dir, requested_n, FILE_M_LABEL, repeat, config['net_id'])
            metadata = {
                'format_version': 1, 'model_source': 'minimum_validation_loss',
                'dataset': 'PM2.5', 'split': split, 'n_requested': requested_n,
                'n_train': n_train, 'filename_m_label': FILE_M_LABEL, 'repeat': int(repeat),
                'net_id': int(config['net_id']), 'training_seed': int(training_seed),
                'model_config': model_config, 'activation': 'ReLU',
                'best_epoch': int(best_epoch), 'epoch_numbering': '1-based',
                'epochs_completed': len(history), 'maximum_epochs': int(epochs),
                'patience': int(patience), 'validation_history': history,
                'selection_rule': 'minimum validation MSE; earliest epoch wins ties',
                'architecture_selection': 'fixed architecture; best epoch selected separately',
                'batch_size': int(batch_size), 'learning_rate': float(learning_rate),
                'optimizer': {'name': 'Adam', 'betas': [0.9, 0.999], 'eps': 1e-8,
                              'weight_decay': 0.0, 'amsgrad': False, 'foreach': False},
                'training_dtype': 'float32', 'data_loader_workers': 0,
                'evaluation_batch_size': 1024, 'feature_columns': FEATURE_COLUMNS,
                'preprocessing': 'z = 2 * ((x - feature_min) / (feature_max - feature_min) - 0.5)',
                'scaling': scaling, 'target': 'natural logarithm of pm25',
                'metrics': metrics,
                'spectral_norms': spectral_norms,
                'bound_definition': 'lipschitz is the product of spectral norms for scaled input z.',
                'raw_bound_definition': 'lipschitz_raw_input includes scaling in W1. Output is log(pm25).',
                'bound_arithmetic': 'CPU float64 SVD; no directed interval rounding',
                'checkpoint_saved': save_weights,
                'checkpoint_file': path.name if save_weights else None,
                'model_state_sha256': state_hash,
                'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
            }
            # Materialize a complete CPU state only for the architecture being saved.
            state = {name: value.detach().cpu().clone()
                     for name, value in model.state_dict().items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'model_state_dict': state, **metadata}, path)
            del state
            # Keep the saved model's metadata beside its weights, outside perf.
            path.with_suffix('.json').write_text(
                json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8'
            )
        records.append({
            'n_train': n_train, 'n_requested': requested_n,
            'train_rows': train_rows, 'valid_rows': split['rows']['valid'],
            'test_rows': split['rows']['test'], 'm_label': FILE_M_LABEL,
            'm_train': measurements[0] if len(set(measurements)) == 1 else None,
            'm_min': min(measurements), 'm_max': max(measurements),
            'run_id': repeat, 'seed': split['subsample_seed'], 'training_seed': training_seed,
            'wide': model_config['hidden_width'], 'depth': model_config['depth'],
            'scaling': scaling, 'batch_size': batch_size, 'learning_rate': learning_rate,
            'train_loss': metrics['train_loss'], 'valid_loss': metrics['valid_loss'],
            'test_loss': metrics['test_loss'], 'lipschitz': upper_bound,
            'lipschitz_raw_input': raw_bound,
            'net_id': config['net_id'], 'best_epoch': best_epoch,
            'model_state_sha256': state_hash,
            'checkpoint_saved': save_weights,
        })
        print(f'n={n_train}, rows={train_rows}, repeat={repeat}, net={config["net_id"]}: '
              f'best epoch={best_epoch}, validation MSE={metrics["valid_loss"]:.10g}, '
              f'Lipschitz upper bound={upper_bound:.10g}, weights saved={save_weights}')
        # Do not retain the previous model while the next architecture is fitted.
        del model

    # File keys match the original PM2.5 plotter. Actual sizes are recorded in the CSV.
    output = results_dir / 'perf' / f'n{requested_n}m{FILE_M_LABEL}s{repeat}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False, float_format='%.17g')
    print(f'Performance saved: {output}')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR,
                        help='Parent directory of perf and checkpoint; default: script directory.')
    parser.add_argument('--n-values', type=int, nargs='+', default=N_VALUES)
    parser.add_argument('--scaling', choices=['original', 'train'], default='original',
                        help='Fit min/max on the filtered full table (original) or the selected training rows (train).')
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--net-ids', type=int, nargs='+', choices=range(6), default=list(range(6)))
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0, etc.')
    args = parser.parse_args()
    if min(args.repeats, args.epochs, args.patience, *args.n_values) < 1:
        parser.error('Sample sizes, repeats, epochs and patience must be positive.')
    dataset = read_pm25(args.data_dir)
    print(f'PM2.5: {dataset[1]["available_train_groups"]} eligible training episodes. '
          f'Scaling: {args.scaling}. Using all complete observations per selected episode.')
    configurations = [config for config in NET_CONFIGS if config['net_id'] in args.net_ids]
    # Sequential execution is portable on Windows and avoids competing GPU workers.
    for n_train in args.n_values:
        for repeat in range(args.repeats):
            run_experiment(
                n_train, repeat, dataset, args.results_dir, configurations,
                args.epochs, args.patience, args.device, args.scaling
            )


if __name__ == '__main__':
    main()
