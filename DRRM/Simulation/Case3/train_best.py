"""Train Case 3 networks; save weights only for depth=5 and hidden_width=400."""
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

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = BASE_DIR / 'data'
DEFAULT_RESULTS_DIR = BASE_DIR
FEATURE_COLUMNS = [f'feature_{index}' for index in range(1, 6)]
FEATURE_RANGES = [
    (-1.0, 1.0),
    (-1.0, 1.0),
    (0.0, 1.0),
    (-1.0, 1.0),
    (0.0, 1.0),
]
N_VALUES = [10, 13, 17, 23, 31, 42, 57, 78, 106, 145, 198, 271, 400]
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


def read_data(path):
    """Use the same explicit feature order in every data split."""
    frame = pd.read_csv(path)
    return (frame[FEATURE_COLUMNS].to_numpy(dtype=np.float32),
            frame['target'].to_numpy(dtype=np.float32))


def validate_input_ranges(data, split_label):
    """Reject non-finite values and features outside the generator's support."""
    inputs, _ = data
    if not np.all(np.isfinite(inputs)):
        raise ValueError(f'{split_label} inputs contain non-finite values.')
    lows = np.array([lo for lo, _ in FEATURE_RANGES], dtype=np.float32)
    highs = np.array([hi for _, hi in FEATURE_RANGES], dtype=np.float32)
    below = inputs < lows
    above = inputs > highs
    if np.any(below) or np.any(above):
        # Report which feature is offending, to make debugging easy.
        offending = []
        for index, name in enumerate(FEATURE_COLUMNS):
            if np.any(below[:, index]) or np.any(above[:, index]):
                actual_min = float(np.min(inputs[:, index]))
                actual_max = float(np.max(inputs[:, index]))
                offending.append(
                    f'{name}: expected [{lows[index]:.2f}, {highs[index]:.2f}], '
                    f'observed [{actual_min:.6f}, {actual_max:.6f}]'
                )
        detail = '; '.join(offending)
        raise ValueError(f'{split_label} inputs are outside the data-generator support: {detail}')


class ReLUNet(nn.Module):
    """Depth counts linear layers, so depth=5 means four ReLU hidden layers."""

    def __init__(self, input_dim=5, hidden_width=400, output_dim=1, depth=5):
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


def run_experiment(n_train, m_train, repeat, data_dir=DEFAULT_DATA_DIR,
                   results_dir=DEFAULT_RESULTS_DIR, net_configs=None, epochs=200,
                   patience=10, device='auto'):
    """Evaluate all requested architectures; persist weights only for L=5, W=400."""
    device = resolve_device(device)
    data_dir, results_dir = Path(data_dir), Path(results_dir)
    net_configs = NET_CONFIGS if net_configs is None else net_configs
    paths = {
        'train': data_dir / 'train_data' / f'n{n_train}m{m_train}s{repeat}.csv',
        # The validation filename uses n_train, as in the supplied data generator.
        'valid': data_dir / 'valid_data' / f'n{n_train}m{m_train}s{repeat}.csv',
        'test': data_dir / 'test_data' / f's{repeat}.csv',
    }
    data = {split: read_data(path) for split, path in paths.items()}
    for split, split_data in data.items():
        validate_input_ranges(split_data, split_label=f'{split} split')
    fingerprints = {split: {'file': path.name, 'sha256': file_sha256(path),
                            'rows': len(data[split][0])}
                    for split, path in paths.items()}
    training_seed = ((int(repeat) + 50) * 20000331) % 2**31
    batch_size, learning_rate = training_hyperparameters(n_train * m_train)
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
        metrics = {f'{split}_loss': evaluate_mse(model, *data[split], device)
                   for split in ('train', 'valid', 'test')}
        upper_bound, spectral_norms = compute_spectral_upper_bound(model)
        metrics['lipschitz_upper'] = upper_bound
        state_hash = model_state_sha256(model.state_dict())
        save_weights = (model_config['depth'] == SAVED_DEPTH
                        and model_config['hidden_width'] == SAVED_WIDTH)
        path = checkpoint_path(results_dir, n_train, m_train, repeat, config['net_id'])
        metadata = {
            'format_version': 1, 'model_source': 'minimum_validation_loss',
            'n_train': int(n_train), 'm_train': int(m_train), 'repeat': int(repeat),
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
            'input_domain': [[float(lo), float(hi)] for lo, hi in FEATURE_RANGES],
            'preprocessing': 'raw coordinates; no feature normalization',
            'data_files': fingerprints, 'metrics': metrics,
            'spectral_norms': spectral_norms,
            'bound_definition': 'product of linear-layer Euclidean operator norms',
            'bound_arithmetic': 'CPU float64 SVD; no directed interval rounding',
            'checkpoint_saved': save_weights,
            'checkpoint_file': path.name if save_weights else None,
            'model_state_sha256': state_hash,
            'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
        }
        if save_weights:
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
            'n_train': n_train, 'm_train': m_train,
            'train_loss': metrics['train_loss'], 'valid_loss': metrics['valid_loss'],
            'test_loss': metrics['test_loss'], 'lipschitz': upper_bound,
            'net_id': config['net_id'], 'best_epoch': best_epoch,
            'model_state_sha256': metadata['model_state_sha256'],
            'checkpoint_saved': save_weights,
        })
        print(f'n={n_train}, m={m_train}, repeat={repeat}, net={config["net_id"]}: '
              f'best epoch={best_epoch}, validation MSE={metrics["valid_loss"]:.10g}, '
              f'Lipschitz upper bound={upper_bound:.10g}, weights saved={save_weights}')
        # Do not retain the previous model while the next architecture is fitted.
        del model, metadata

    output = results_dir / 'perf' / f'n{n_train}m{m_train}s{repeat}.csv'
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
    parser.add_argument('--m', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--patience', type=int, default=10)
    parser.add_argument('--net-ids', type=int, nargs='+', choices=range(6), default=list(range(6)))
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda:0, etc.')
    args = parser.parse_args()
    configurations = [config for config in NET_CONFIGS if config['net_id'] in args.net_ids]
    # Sequential execution is portable on Windows and avoids competing GPU workers.
    for n_train in args.n_values:
        for repeat in range(args.repeats):
            run_experiment(
                n_train, args.m, repeat, args.data_dir, args.results_dir,
                configurations, args.epochs, args.patience, args.device
            )


if __name__ == '__main__':
    main()
