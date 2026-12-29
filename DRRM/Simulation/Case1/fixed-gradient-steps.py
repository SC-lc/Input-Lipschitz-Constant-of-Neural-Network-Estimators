"""Case 1 ablation with a fixed-gradient-step ablation for net_id=3 (L=5, W=400).

Train for exactly 5,000 Adam updates by default, with early stopping disabled.
Validate every 100 updates and at the final update. For each repeat, retain
the earliest evaluated step with the lowest validation MSE. Use its weights
for both the spectral upper bound and the beta=1 empirical Lipschitz estimate.
The selected step can differ across repeats and sample sizes.
"""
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
DEFAULT_RESULTS_DIR = BASE_DIR / 'Ablation' / 'fixed-gradient-steps'
FEATURE_COLUMNS = [f'feature_{index}' for index in range(1, 6)]
N_VALUES = [10, 13, 17, 23, 31, 42, 57, 78, 106, 145, 198, 271, 400]

DEFAULT_MAX_STEPS = 5000
DEFAULT_EVAL_INTERVAL = 100
FIXED_BATCH_SIZE = 64
FIXED_LEARNING_RATE = 0.001
NET_ID = 3
MODEL_CONFIG = dict(input_dim=len(FEATURE_COLUMNS), hidden_width=400, output_dim=1, depth=5)
TEST_FRACTION = 0.05
N_TRIALS = 1000
PERTURB_SCALE = 0.01
BASE_SEED = 42
MIN_DISTANCE = 1e-10


# Use the same initialization, validation, and checkpoint checks as train_best.py.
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


def fit_model(x_train, y_train, x_valid, y_valid, model_config, training_seed,
              max_steps=DEFAULT_MAX_STEPS, eval_interval=DEFAULT_EVAL_INTERVAL,
              device='cpu'):
    """Run exactly max_steps optimizer updates, then restore the validation winner."""
    if max_steps < 1 or eval_interval < 1:
        raise ValueError('max_steps and eval_interval must be positive.')
    if not len(x_train) or not len(x_valid):
        raise ValueError('Training and validation sets must be nonempty.')
    configure_determinism(training_seed)
    device = torch.device(device)
    model = ReLUNet(**model_config).to(device)
    generator = torch.Generator(device='cpu').manual_seed(int(training_seed))
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train)),
        batch_size=FIXED_BATCH_SIZE, shuffle=True, num_workers=0, generator=generator
    )
    optimizer = torch.optim.Adam(
        model.parameters(), lr=FIXED_LEARNING_RATE, betas=(0.9, 0.999), eps=1e-8,
        weight_decay=0.0, amsgrad=False, foreach=False
    )
    validation_steps, history = [], []
    best_loss, best_step, best_state = math.inf, 0, None
    steps_per_epoch = len(loader)
    total_gradient_steps = 0

    model.train()
    # Starting a fresh pass reshuffles the data. Include the last short batch.
    while total_gradient_steps < max_steps:
        for inputs, targets in loader:
            inputs, targets = inputs.to(device), targets.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = nn.functional.mse_loss(model(inputs).reshape(-1), targets)
            loss.backward()
            optimizer.step()
            total_gradient_steps += 1

            # Validate the final step exactly once, even between regular checks.
            final_step = total_gradient_steps == max_steps
            if total_gradient_steps % eval_interval == 0 or final_step:
                validation_loss = evaluate_mse(model, x_valid, y_valid, device)
                if not math.isfinite(validation_loss):
                    raise ValueError('Validation MSE is not finite.')
                validation_steps.append(total_gradient_steps)
                history.append(validation_loss)
                if validation_loss < best_loss:
                    best_loss, best_step = validation_loss, total_gradient_steps
                    best_state = {name: value.detach().cpu().clone()
                                  for name, value in model.state_dict().items()}
                model.train()
            if final_step:
                break

    model.load_state_dict(best_state, strict=True)
    model.eval()
    # A run may end partway through its final epoch. Count complete passes separately.
    full_epochs, partial_steps = divmod(total_gradient_steps, steps_per_epoch)
    training_info = {
        'max_steps': int(max_steps), 'eval_interval': int(eval_interval),
        'total_gradient_steps': total_gradient_steps, 'steps_per_epoch': steps_per_epoch,
        'epochs_completed': full_epochs, 'steps_in_partial_epoch': partial_steps,
        'validation_steps': validation_steps, 'validation_history': history,
        'best_step': best_step, 'best_epoch': (best_step - 1) // steps_per_epoch + 1,
        'best_validation_mse': best_loss, 'early_stopping': False,
        'step_numbering': '1-based', 'epoch_numbering': '1-based',
        'selection_rule': 'earliest evaluated step with minimum validation MSE',
    }
    return model, training_info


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


# As in train_holder.py, resample until each center has 1,000 valid in-domain perturbations.
def sample_valid_perturbations(center, n_samples, scale, generator, sampling_stats=None):
    """Replace rejected proposals until exactly n_samples valid points are collected.

    valid_proposal_count includes surplus accepted candidates in the final batch;
    used_perturbation_count counts only the points returned for metric evaluation.
    """
    if n_samples < 1 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('The sample count and Gaussian scale must be positive.')
    if not bool(torch.isfinite(center).all()) or not bool(((center >= 0) & (center <= 1)).all()):
        raise ValueError('Test centers must have finite coordinates in [0,1].')
    batches, distance_batches = [], []
    accepted, proposed = 0, 0
    proposal_limit = max(10000, 1000 * n_samples)
    while accepted < n_samples:
        if proposed >= proposal_limit:
            raise RuntimeError('Rejection sampling exhausted its proposal budget. '
                               'Check the Gaussian scale and minimum distance.')
        batch_size = min(max(32, n_samples - accepted), proposal_limit - proposed)
        noise = torch.randn(
            batch_size, center.shape[1], dtype=torch.float64,
            device='cpu', generator=generator
        ).to(center.device) * float(scale)
        candidates = center + noise
        in_domain = ((candidates >= 0.0) & (candidates <= 1.0)).all(dim=1)
        distances = torch.linalg.vector_norm(candidates - center, dim=1)
        valid = in_domain & (distances > MIN_DISTANCE)
        valid_count = int(valid.sum().item())
        take = min(valid_count, n_samples - accepted)
        if take:
            batches.append(candidates[valid][:take])
            distance_batches.append(distances[valid][:take])
        accepted += take
        proposed += batch_size
        if sampling_stats is not None:
            counts = {
                'proposal_count': batch_size,
                'valid_proposal_count': valid_count,
                'used_perturbation_count': take,
                'out_of_domain_count': int((~in_domain).sum().item()),
                'too_close_count': int((in_domain & (distances <= MIN_DISTANCE)).sum().item()),
            }
            for key, value in counts.items():
                sampling_stats[key] = sampling_stats.get(key, 0) + value
    return torch.cat(batches, dim=0), torch.cat(distance_batches, dim=0)


@torch.no_grad()
def estimate_holder_beta1_complexity(model, centers, perturbation_seed, device, sampling_stats):
    """Compute the beta=1 difference quotients from function values without gradients."""
    model = model.to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    centers = torch.as_tensor(centers, dtype=torch.float64, device=device)
    generator = torch.Generator(device='cpu').manual_seed(int(perturbation_seed))
    local_maxima = np.zeros(len(centers), dtype=np.float64)

    for index in range(len(centers)):
        center = centers[index:index + 1]
        base_value = model(center).reshape(-1)
        candidates, distances = sample_valid_perturbations(
            center, N_TRIALS, PERTURB_SCALE, generator, sampling_stats
        )
        values = model(candidates).reshape(-1)
        ratios = (values - base_value).abs() / distances
        local_maxima[index] = ratios.max().item()
        if (index + 1) % 50 == 0:
            print(f'Processed {index + 1}/{len(centers)} test centers')

    return float(local_maxima.max()), local_maxima


def evaluate_saved_beta1(path, test_path, n_train, m_train, repeat, device='cpu',
                         *, max_steps=DEFAULT_MAX_STEPS, eval_interval=DEFAULT_EVAL_INTERVAL):
    """Reload the best model for this repeat and verify its run ID, weights, and test set."""
    configure_determinism(BASE_SEED)
    device = resolve_device(device)
    model, checkpoint = load_best_model(path)
    for key, expected in [('n_train', n_train), ('m_train', m_train), ('repeat', repeat),
                          ('net_id', NET_ID), ('batch_size', FIXED_BATCH_SIZE),
                          ('learning_rate', FIXED_LEARNING_RATE), ('model_config', MODEL_CONFIG),
                          ('early_stopping', False), ('max_steps', max_steps),
                          ('total_gradient_steps', max_steps), ('eval_interval', eval_interval)]:
        if checkpoint[key] != expected:
            raise ValueError(f'Checkpoint mismatch: {key}.')
    if file_sha256(test_path) != checkpoint['data_files']['test']['sha256']:
        raise ValueError('Test CSV differs from the file recorded in the checkpoint.')
    test_inputs, _ = read_data(test_path)
    sample_count = max(1, int(len(test_inputs) * TEST_FRACTION))
    seeds = np.random.SeedSequence(
        [BASE_SEED, int(n_train), int(m_train), int(repeat)]
    ).generate_state(2)
    point_seed, perturbation_seed = (int(value) for value in seeds)
    indices = np.random.default_rng(point_seed).choice(
        len(test_inputs), sample_count, replace=False
    )
    stats = {}
    value, local_maxima = estimate_holder_beta1_complexity(
        model, test_inputs[indices], perturbation_seed, device, stats
    )
    if stats['used_perturbation_count'] != sample_count * N_TRIALS:
        raise RuntimeError('The number of accepted perturbations is incorrect.')
    details = {
        'beta': 1.0, 'empirical_metric': value, 'metric_type': 'sampled_lipschitz_lower_bound',
        'model_state_sha256': checkpoint['model_state_sha256'],
        'best_step': checkpoint['best_step'], 'best_epoch': checkpoint['best_epoch'],
        'test_fraction': TEST_FRACTION,
        'selected_test_indices': indices.tolist(), 'base_seed': BASE_SEED,
        'point_seed': point_seed, 'perturbation_seed': perturbation_seed,
        'n_trials_per_test_point': N_TRIALS, 'perturb_scales': [PERTURB_SCALE],
        'minimum_actual_distance': MIN_DISTANCE, 'input_distance_norm': 'Euclidean',
        'sampling_method': 'rejection_sampling_without_projection',
        'valid_pair_count': stats['used_perturbation_count'], 'sampling_counts': stats,
        'acceptance_rate': stats['valid_proposal_count'] / stats['proposal_count'],
        'evaluation_dtype': 'float64', 'pointwise_maxima': {'1.0': local_maxima.tolist()},
        'environment': runtime_info(device),
    }
    return value, details


def train_and_compute_complexities(n_train, m_train, repeat, data_dir, results_dir,
                                   max_steps=DEFAULT_MAX_STEPS, eval_interval=DEFAULT_EVAL_INTERVAL,
                                   device='auto', eval_device='cpu'):
    """Select by validation MSE over the full training run and report two metrics."""
    device = resolve_device(device)
    data_dir, results_dir = Path(data_dir), Path(results_dir)
    paths = {
        'train': data_dir / 'train_data' / f'n{n_train}m{m_train}s{repeat}.csv',
        # The validation filename uses n_train, as in the supplied data generator.
        'valid': data_dir / 'valid_data' / f'n{n_train}m{m_train}s{repeat}.csv',
        'test': data_dir / 'test_data' / f's{repeat}.csv',
    }
    data = {split: read_data(path) for split, path in paths.items()}
    for inputs, _ in data.values():
        if np.any(inputs < 0.0) or np.any(inputs > 1.0):
            raise ValueError('Case 1 expects raw input coordinates in [0,1]^5.')
    fingerprints = {split: {'file': path.name, 'sha256': file_sha256(path),
                            'rows': len(data[split][0])}
                    for split, path in paths.items()}
    training_seed = ((int(repeat) + 50) * 20000331) % 2**31
    model_config = MODEL_CONFIG.copy()
    model, training_info = fit_model(
        *data['train'], *data['valid'], model_config, training_seed,
        max_steps, eval_interval, device
    )
    # fit_model has restored the best weights for this repeat. Keep every repeat
    # regardless of its spectral bound or empirical Lipschitz estimate.
    upper_bound, spectral_norms = compute_spectral_upper_bound(model)
    path = checkpoint_path(results_dir, n_train, m_train, repeat, NET_ID)
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    state_hash = model_state_sha256(state)
    metadata = {
        'format_version': 1, 'model_source': 'minimum_validation_loss',
        'n_train': int(n_train), 'm_train': int(m_train), 'repeat': int(repeat),
        'net_id': NET_ID, 'training_seed': int(training_seed),
        'model_config': model_config, 'activation': 'ReLU',
        **training_info,
        'architecture_selection': 'fixed architecture with step selection per repeat',
        'batch_size': FIXED_BATCH_SIZE, 'learning_rate': FIXED_LEARNING_RATE,
        'optimizer': {'name': 'Adam', 'betas': [0.9, 0.999], 'eps': 1e-8,
                      'weight_decay': 0.0, 'amsgrad': False, 'foreach': False},
        'training_dtype': 'float32', 'data_loader_workers': 0,
        'evaluation_batch_size': 1024, 'feature_columns': FEATURE_COLUMNS,
        'input_domain': [[0.0, 1.0] for _ in FEATURE_COLUMNS],
        'preprocessing': 'raw coordinates; no feature normalization',
        'data_files': fingerprints, 'metrics': {'lipschitz_upper': upper_bound},
        'spectral_norms': spectral_norms,
        'bound_definition': 'product of linear-layer Euclidean operator norms',
        'bound_arithmetic': 'CPU float64 SVD; no directed interval rounding',
        'checkpoint_saved': True,
        'checkpoint_file': path.name,
        'model_state_sha256': state_hash,
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state, **metadata}, path)
    del model, state, data

    # Reload and verify the checkpoint as in train_holder.py. Evaluate in float64 on the CPU by default.
    holder_beta1, details = evaluate_saved_beta1(
        path, paths['test'], n_train, m_train, repeat, eval_device,
        max_steps=max_steps, eval_interval=eval_interval
    )
    if any(details[key] != metadata[key] for key in ('model_state_sha256', 'best_step', 'best_epoch')):
        raise RuntimeError('The two metrics must use the same validation winner.')
    metadata['empirical_beta1'] = details
    path.with_suffix('.json').write_text(
        json.dumps(metadata, sort_keys=True, indent=2, allow_nan=False), encoding='utf-8'
    )
    return (upper_bound, holder_beta1, training_info['best_epoch'],
            training_info['best_step'], training_info['best_validation_mse'])


def run_single_experiment(n_train, m_train, seed, nocuda=9, save_dir=DEFAULT_RESULTS_DIR,
                          *, data_dir=DEFAULT_DATA_DIR, max_steps=DEFAULT_MAX_STEPS,
                          eval_interval=DEFAULT_EVAL_INTERVAL, device=None, eval_device='cpu'):
    """Write one row per (n, seed) using the original filenames and three-column CSV format."""
    if device is None:
        device = {-1: 'cpu', 0: 'cuda:0', 1: 'cuda:1'}.get(nocuda, 'auto')
    upper, empirical, epoch, step, loss = train_and_compute_complexities(
        n_train, m_train, seed, data_dir, save_dir, max_steps, eval_interval, device, eval_device
    )
    save_path = Path(save_dir) / f'n{n_train}s{seed}.csv'
    result_df = pd.DataFrame([{
        'n': n_train, 'lipschitz_constant': upper, 'holder_constant': empirical,
    }])
    result_df.to_csv(save_path, index=False, float_format='%.17g')
    print(f'n={n_train}, m={m_train}, repeat={seed}, total updates={max_steps}, '
          f'best step={step}, best epoch={epoch}, '
          f'validation MSE={loss:.10g}, upper={upper:.10g}, beta=1={empirical:.10g}')
    print(f'Saved: {save_path}')
    return result_df


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR,
                        help='Override the output directory for CSV files and checkpoints.')
    parser.add_argument('--n-values', type=int, nargs='+', default=N_VALUES)
    parser.add_argument('--m', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--max-steps', type=int, default=DEFAULT_MAX_STEPS,
                        help='Number of Adam updates per repeat (default: 5000).')
    parser.add_argument('--eval-interval', type=int, default=DEFAULT_EVAL_INTERVAL,
                        help='Validate every N updates and at the final step (default: 100).')
    parser.add_argument('--device', default='auto', help='Training device: auto, cpu, cuda:0, ...')
    parser.add_argument('--eval-device', default='cpu', help='Device for beta=1, default: cpu.')
    args = parser.parse_args()
    if min(args.max_steps, args.eval_interval, args.repeats, args.m, *args.n_values) < 1:
        parser.error('Steps, evaluation interval, repeats, m, and all n values must be positive.')
    print(f'Fixed updates={args.max_steps}, eval_interval={args.eval_interval}, early stopping disabled, '
          f'batch_size={FIXED_BATCH_SIZE}, lr={FIXED_LEARNING_RATE}, '
          f'L={MODEL_CONFIG["depth"]}, W={MODEL_CONFIG["hidden_width"]}')
    for n_train in args.n_values:
        for seed in range(args.repeats):
            run_single_experiment(
                n_train, args.m, seed, save_dir=args.results_dir, data_dir=args.data_dir,
                max_steps=args.max_steps, eval_interval=args.eval_interval,
                device=args.device, eval_device=args.eval_device
            )


if __name__ == '__main__':
    main()
