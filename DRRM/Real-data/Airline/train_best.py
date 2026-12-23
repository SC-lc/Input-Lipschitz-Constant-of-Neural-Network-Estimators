"""Train DRRM on Airline data."""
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
import shutil
import subprocess
import tempfile
import warnings

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_FILE = BASE_DIR / 'data' / 'datahao' / 'data2008.Rdata'
DEFAULT_RESULTS_DIR = BASE_DIR
FEATURE_COLUMNS = ['t']
# The original experiment uses these requests to seed the group shuffle.
N_VALUES = [1, 2, 5, 10, 25, 50, 100, 250, 500, 1000, 1500, 2000, 3000, 4000, 5270]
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


def find_rscript(executable=None):
    """Locate Rscript without requiring the Python rpy2 package."""
    if executable:
        return str(executable)
    found = shutil.which('Rscript')
    if found:
        return found
    binary = 'Rscript.exe' if os.name == 'nt' else 'Rscript'
    if os.environ.get('R_HOME'):
        candidate = Path(os.environ['R_HOME']) / 'bin' / binary
        if candidate.is_file():
            return str(candidate)
    if os.name == 'nt':
        for root in (Path(os.environ.get('ProgramFiles', 'C:/Program Files')) / 'R', Path('D:/R')):
            matches = sorted(root.glob('R-*/bin/Rscript.exe'))
            if matches:
                return str(matches[-1])
    raise FileNotFoundError('Rscript was not found. Supply --rscript with its full path.')


def load_airline_data(path, rscript=None):
    """Read the two lists of 50 paired observations per group once, in R order."""
    path = Path(path).resolve(strict=True)
    # A binary transfer preserves the stored doubles, including on Windows.
    expression = (
        'args <- commandArgs(trailingOnly=TRUE); '
        'e <- new.env(); load(args[1], envir=e); '
        'd <- e[["data"]]; x <- d[[1L]]; y <- d[[2L]]; '
        'stopifnot(length(x)>0L, length(x)==length(y), '
        'all(lengths(x)==50L), all(lengths(y)==50L)); '
        'writeBin(as.double(unlist(d[1:2], use.names=FALSE)), '
        'args[2], size=8L, endian="little")'
    )
    with tempfile.TemporaryDirectory() as tmp:
        dest = Path(tmp) / 'airline.bin'
        subprocess.run([find_rscript(rscript), '--vanilla', '-e', expression,
                        str(path), str(dest)], check=True)
        pairs = np.fromfile(dest, dtype='<f8').reshape(2, -1, 50)
    if not np.isfinite(pairs).all():
        raise ValueError('The Airline covariates and responses must be finite.')
    return pairs[0], pairs[1]


def build_real_data_split(data_obj, n_train, repeat, m_train=20):
    """Preserve the Airline group split and within-group sampling order."""
    x, y = data_obj
    if x.ndim != 2 or x.shape != y.shape or x.shape[1] != 50:
        raise ValueError('Expected matching Airline arrays of shape (groups, 50).')
    if n_train < 1 or not 1 <= m_train <= 50:
        raise ValueError('n must be positive and m must be in [1, 50].')
    # The original split shuffles whole groups before sampling time points.
    split_seed = 123456 + 1000 * repeat + n_train
    ids = list(range(len(x)))
    random.Random(split_seed).shuffle(ids)
    test_size = int(len(ids) * 0.2)
    train_size = int((len(ids) - test_size) * 0.8)
    cut = test_size + train_size
    groups = {
        'train': ids[test_size:cut][:n_train],
        'valid': ids[cut:][:max(1, n_train // 4)],
        'test': ids[:test_size],
    }
    if not all(groups.values()):
        raise ValueError('Each split must contain at least one group.')
    if len(groups['train']) < n_train:
        warnings.warn(
            f'Requested n={n_train}, but the Airline split has only '
            f'{len(groups["train"])} training groups. The CSV reports the actual n_train.',
            stacklevel=2,
        )

    data = {}
    for split, factor in (('train', 1), ('valid', 6), ('test', 11)):
        selected = groups[split]
        observations = []
        for group in selected:
            order = list(range(50))
            random.Random(123 * group * factor + repeat).shuffle(order)
            observations.append(order[:m_train])
        rows = np.asarray(selected)[:, None]
        cols = np.asarray(observations)
        # A one-dimensional target prevents accidental broadcasting in MSE.
        data[split] = (x[rows, cols].astype(np.float32).reshape(-1, 1),
                       y[rows, cols].astype(np.float32).reshape(-1))
    return data, split_seed, groups


class ReLUNet(nn.Module):
    """Depth counts linear layers, so depth=5 means four ReLU hidden layers."""

    def __init__(self, input_dim=1, hidden_width=400, output_dim=1, depth=5):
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


def run_experiment(n_train, m_train, repeat, data_obj, data_source,
                   results_dir=DEFAULT_RESULTS_DIR, net_configs=None, epochs=200,
                   patience=10, device='auto'):
    """Select one epoch independently for each architecture on the same group split."""
    device = resolve_device(device)
    results_dir = Path(results_dir)
    net_configs = NET_CONFIGS if net_configs is None else net_configs
    requested_n = int(n_train)
    data, split_seed, groups = build_real_data_split(data_obj, requested_n, repeat, m_train)
    n_train = len(groups['train'])
    # Use the Case 1 training seed independently of the Airline sampling seed.
    training_seed = ((int(repeat) + 50) * 20000331) % 2**31
    batch_size, learning_rate = training_hyperparameters(len(data['train'][0]))
    records = []

    for config in net_configs:
        model_config = {
            'input_dim': data['train'][0].shape[1], 'hidden_width': int(config['hidden_width']),
            'output_dim': 1, 'depth': int(config['depth']),
        }
        model, best_epoch, history = fit_model(
            *data['train'], *data['valid'], model_config, training_seed,
            epochs, patience, batch_size, learning_rate, device
        )
        # Evaluate the three splits and the spectral product on the same restored state.
        metrics = {f'{split}_loss': evaluate_mse(model, *data[split], device)
                   for split in ('train', 'valid', 'test')}
        upper_bound, spectral_norms = compute_spectral_upper_bound(model)
        metrics['lipschitz_upper'] = upper_bound
        state_hash = model_state_sha256(model.state_dict())
        save_weights = (model_config['depth'] == SAVED_DEPTH
                        and model_config['hidden_width'] == SAVED_WIDTH)
        if save_weights:
            path = checkpoint_path(results_dir, requested_n, m_train, repeat, config['net_id'])
            metadata = {
                'format_version': 1, 'model_source': 'minimum_validation_loss',
                'dataset': 'Airline', 'data_source': data_source,
                'n_requested': requested_n, 'n_train': n_train, 'm_train': int(m_train),
                'repeat': int(repeat), 'net_id': int(config['net_id']),
                'split_seed': split_seed, 'group_ids_zero_based': groups,
                'measurement_sampling': 'shuffle 0..49 with random.Random(123 * group * factor + repeat), take first m',
                'sampling_factors': {'train': 1, 'valid': 6, 'test': 11},
                'rows': {s: len(x) for s, (x, _) in data.items()},
                'training_seed': int(training_seed), 'model_config': model_config,
                'activation': 'ReLU', 'best_epoch': int(best_epoch), 'epoch_numbering': '1-based',
                'epochs_completed': len(history), 'maximum_epochs': int(epochs),
                'patience': int(patience), 'validation_history': history,
                'selection_rule': 'minimum validation MSE; earliest epoch wins ties',
                'architecture_selection': 'fixed architecture; best epoch selected separately',
                'batch_size': int(batch_size), 'learning_rate': float(learning_rate),
                'optimizer': {'name': 'Adam', 'betas': [0.9, 0.999], 'eps': 1e-8,
                              'weight_decay': 0.0, 'amsgrad': False, 'foreach': False},
                'training_dtype': 'float32', 'data_loader_workers': 0,
                'evaluation_batch_size': 1024, 'feature_columns': FEATURE_COLUMNS,
                'target_column': 'y', 'preprocessing': 'Use stored t and y without further scaling.',
                'metrics': metrics, 'spectral_norms': spectral_norms,
                'bound_definition': 'product of linear-layer Euclidean operator norms with respect to stored t',
                'bound_arithmetic': 'CPU float64 SVD; no directed interval rounding',
                'checkpoint_saved': True, 'checkpoint_file': path.name,
                'model_state_sha256': state_hash,
                'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
            }
            state = {name: value.detach().cpu().clone()
                     for name, value in model.state_dict().items()}
            path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({'model_state_dict': state, **metadata}, path)
            path.with_suffix('.json').write_text(
                json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8'
            )
            del state, metadata
        records.append({
            'n_train': n_train, 'm_train': m_train,
            'train_loss': metrics['train_loss'], 'valid_loss': metrics['valid_loss'],
            'test_loss': metrics['test_loss'], 'lipschitz': upper_bound,
            'net_id': config['net_id'], 'best_epoch': best_epoch,
            'model_state_sha256': state_hash, 'checkpoint_saved': save_weights,
            'n_requested': requested_n, 'n_valid': len(groups['valid']),
            'n_test': len(groups['test']), 'repeat': repeat,
        })
        print(f'n={n_train}, m={m_train}, repeat={repeat}, net={config["net_id"]}: '
              f'best epoch={best_epoch}, validation MSE={metrics["valid_loss"]:.10g}, '
              f'Lipschitz upper bound={upper_bound:.10g}, weights saved={save_weights}')
        del model

    # Preserve the requested grid key for existing Airline readers. Plot using n_train.
    output = results_dir / 'perf' / f'n{requested_n}m{m_train}s{repeat}.csv'
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(records).to_csv(output, index=False, float_format='%.17g')
    print(f'Performance saved: {output}')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-file', type=Path, default=DEFAULT_DATA_FILE,
                        help='Airline RData file containing the data object.')
    parser.add_argument('--rscript', type=Path, help='Optional path to the Rscript executable.')
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR,
                        help='Parent directory of perf and checkpoint; default: script directory.')
    parser.add_argument('--n-values', type=int, nargs='+', default=N_VALUES,
                        help='Requested training group counts, before limiting to the training pool.')
    parser.add_argument('--m', type=int, default=20, help='Observations per group, from 1 to 50.')
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--net-ids', type=int, nargs='+', choices=range(6), default=list(range(6)))
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0, etc.')
    args = parser.parse_args()
    if min(args.repeats, args.epochs, args.patience, *args.n_values) < 1 or not 1 <= args.m <= 50:
        parser.error('Counts must be positive and m must be at most 50.')
    configurations = [config for config in NET_CONFIGS if config['net_id'] in args.net_ids]
    data_obj = load_airline_data(args.data_file, args.rscript)
    data_source = {'file': args.data_file.name, 'sha256': file_sha256(args.data_file),
                   'total_groups': len(data_obj[0]), 'measurements_per_group': 50}
    for n_train in args.n_values:
        for repeat in range(args.repeats):
            run_experiment(
                n_train, args.m, repeat, data_obj, data_source, args.results_dir,
                configurations, args.epochs, args.patience, args.device
            )


if __name__ == '__main__':
    main()
