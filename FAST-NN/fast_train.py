"""Train the FAST-NN and report the spectral upper bound."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random

import torch
import numpy as np
import scipy
from torch import nn
from torch.utils.data import DataLoader
from scipy.sparse.linalg import eigsh as largest_eigsh

from data.covariate import FactorModel
from data.fast_data import HierarchicalCompositionModels, RegressionDataset
from models.fast_nn import FactorAugmentedSparseThroughputNN


BASE_DIR = Path(__file__).resolve().parent
DATA_RECIPE = 'original_fast_train_eigsh_single_model_v1'
DEFAULT_CONFIG = {
    'n': 1000, 'm': 200, 'p': 1000, 'r': 4, 's': 5, 'r_bar': 10,
    'width': 300, 'depth': 4, 'seed': 2, 'batch_size': 64,
    'hcm_id': 0, 'hp_lambda': 0.0108, 'hp_tau': 0.005,
    'epochs': 200, 'n_test': 10000,
}


def set_seed(seed):
    """Use the original three seed calls; keep the original backend settings."""
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    random.seed(int(seed))


def derive_seed(seed, *identifiers):
    """Used only for empirical probes, never for model training or shuffling."""
    return int(np.random.SeedSequence([int(seed), *map(int, identifiers)]).generate_state(1)[0])


def resolve_device(value='auto'):
    if value == 'auto':
        return torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    return torch.device(value)


def runtime_info(device):
    device = torch.device(device)
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': str(np.__version__), 'scipy': str(scipy.__version__),
        'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'device': str(device), 'torch_threads': torch.get_num_threads(),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
    }


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f'{array.dtype}|{array.shape}\n'.encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def model_state_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}\n'.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def checkpoint_path(output_dir, n, seed):
    return Path(output_dir) / 'checkpoint' / f'n{n}s{seed}_fast-nn_best.pt'


def pack_rng_state():
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {'algorithm': algorithm, 'keys': keys.tolist(), 'position': int(position),
            'has_gauss': int(has_gauss), 'cached_gaussian': float(cached_gaussian)}


def prepare_data(config):
    """Retain the original global NumPy draw order and raw float64 arrays."""
    response_model = HierarchicalCompositionModels(config['hcm_id'])
    factor_model = FactorModel(p=config['p'], r=config['r'], b_f=1, b_u=1)

    def fast_data(n, noise_level):
        observed, factors, errors = factor_model.sample(n=n, latent=True)
        latent = np.concatenate([factors, errors[:, :config['s']]], 1)
        response = response_model.sample(latent)
        noise = np.random.normal(0, noise_level, (n, 1))
        return {'observed': observed, 'y': response + noise}

    data = {'train': fast_data(config['n'], 0.3),
            'valid': fast_data(config['n'] * 3 // 10, 0.3)}
    test_rng_state = pack_rng_state()
    data['test'] = fast_data(config['n_test'], 0.0)
    datasets = {key: RegressionDataset(value['observed'], value['y'])
                for key, value in data.items()}
    # All three loaders retain shuffle=True and the shared global RNG.
    loaders = {key: DataLoader(datasets[key], batch_size=config['batch_size'], shuffle=True)
               for key in ('train', 'test', 'valid')}
    unlabelled, _, _ = factor_model.sample(n=config['m'], latent=True)
    return factor_model, data, datasets, loaders, unlabelled, test_rng_state


def compute_projection(unlabelled, config):
    """Use the original eigsh call, ordering, scaling, and reconstruction formula."""
    covariance = np.matmul(np.transpose(unlabelled), unlabelled)
    _, eigenvectors = largest_eigsh(covariance, config['r_bar'], which='LM')
    dp_matrix = eigenvectors / np.sqrt(config['p'])
    estimated_factors = np.matmul(unlabelled, dp_matrix)
    factor_covariance = np.matmul(np.transpose(estimated_factors), estimated_factors)
    cross_covariance = np.matmul(np.transpose(estimated_factors), unlabelled)
    rs_matrix = np.matmul(np.linalg.pinv(factor_covariance), cross_covariance)
    return dp_matrix, rs_matrix


def build_model(config, dp_matrix, rs_matrix):
    return FactorAugmentedSparseThroughputNN(
        p=config['p'], r_bar=config['r_bar'], depth=config['depth'], width=config['width'],
        sparsity=config['r_bar'], dp_mat=dp_matrix, rs_mat=rs_matrix
    )


def train_loop(loader, model, loss_fn, optimizer, device, penalty_weight, tau):
    """Preserve the original FAST-NN updates and online loss aggregation."""
    loss_sum = 0.0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        prediction = model(x, is_training=True)
        loss = loss_fn(prediction, y)
        loss_sum += loss.item()
        regularization = model.regularization_loss(tau)
        loss += penalty_weight * regularization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    return loss_sum / len(loader)


def test_loop(loader, model, loss_fn, device):
    """Preserve the original mean of batch MSEs for validation selection."""
    loss_sum = 0
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            prediction = model(x, is_training=False)
            loss_sum += loss_fn(prediction, y).item()
    return loss_sum / len(loader)


def fit_best_model(model, loaders, config, device, penalty_weight):
    loss_fn = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.995)
    best_valid, best_state, best_epoch = 1e9, None, None
    validation_history, online_training_history = [], []
    anneal_rate = (config['hp_tau'] * 20 - config['hp_tau']) / config['epochs']
    anneal_tau = config['hp_tau'] * 20
    for epoch in range(config['epochs']):
        anneal_tau -= anneal_rate
        online_loss = train_loop(loaders['train'], model, loss_fn, optimizer,
                                 device, penalty_weight, anneal_tau)
        scheduler.step()
        validation_loss = test_loop(loaders['valid'], model, loss_fn, device)
        online_training_history.append(online_loss)
        validation_history.append(validation_loss)
        if validation_loss < best_valid:
            best_valid, best_epoch = validation_loss, epoch + 1
            # Preserve the conditional shuffled test pass and its RNG consumption.
            test_loop(loaders['test'], model, loss_fn, device)
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: validation error={validation_loss:.8g}; best={best_valid:.8g}')
    if best_state is None:
        raise RuntimeError('No epoch improved the original initial validation threshold of 1e9.')
    model.load_state_dict(best_state, strict=True)
    return model.eval(), best_epoch, validation_history, online_training_history


@torch.no_grad()
def evaluate_mse(model, data, device, batch_size):
    """Measure the fixed best model; weight observations equally, including the tail batch."""
    model.eval()
    total = 0.0
    for start in range(0, len(data['y']), batch_size):
        x = torch.as_tensor(data['observed'][start:start + batch_size], dtype=torch.float32, device=device)
        y = torch.as_tensor(data['y'][start:start + batch_size], dtype=torch.float32, device=device)
        prediction = model(x, is_training=False)
        total += (prediction.double() - y.double()).square().sum().item()
    return total / len(data['y'])


@torch.no_grad()
def compute_spectral_upper_bound(model):
    """Account for the residual branch and concatenation in the FAST-NN graph."""
    A = model.diversified_projection.weight.detach().cpu().double()
    R = model.reconstruct.weight.detach().cpu().double()
    S = model.variable_selection.weight.detach().cpu().double()
    T = torch.cat((A, S - (S @ R) @ A), dim=0)
    feature_norm = torch.linalg.svdvals(T)[0].item()
    norms = [torch.linalg.svdvals(layer.weight.detach().cpu().double())[0].item()
             for layer in model.relu_stack if isinstance(layer, nn.Linear)]
    upper = feature_norm
    for norm in norms:
        upper *= norm
    return upper, {'feature_map_norm': feature_norm, 'prediction_layer_norms': norms,
                   'formula': '||[A; S-(S R)A]||_2 * product_l ||W_l||_2',
                   'relu_lipschitz_factors': 1.0,
                   'arithmetic': 'CPU float64 SVD; no directed interval rounding'}


def run_experiment(config=None, output_dir=BASE_DIR, device='auto', performance_dir=None):
    config = {**DEFAULT_CONFIG, **({} if config is None else config)}
    if config['n'] * 3 // 10 < 1 or config['epochs'] < 1:
        raise ValueError('Use n >= 4 and at least one training epoch.')
    output_dir, device = Path(output_dir), resolve_device(device)
    set_seed(config['seed'])
    factor_model, data, datasets, loaders, unlabelled, test_state = prepare_data(config)
    dp_matrix, rs_matrix = compute_projection(unlabelled, config)
    # Keep the original n=1000 residual reconstruction diagnostic and NumPy draws.
    diagnostic_x, _, diagnostic_u = factor_model.sample(n=1000, latent=True)
    estimated_u = diagnostic_x - np.matmul(np.matmul(diagnostic_x, dp_matrix), rs_matrix)
    reconstruction_error = np.max(np.abs(diagnostic_u - estimated_u))

    model = build_model(config, dp_matrix, rs_matrix).to(device)
    initialization_hash = model_state_sha256(model.state_dict())
    penalty_weight = np.log(config['p']) / config['n'] * 1.3
    model, best_epoch, validation_history, online_history = fit_best_model(
        model, loaders, config, device, penalty_weight
    )
    metrics = {
        'train_mse': evaluate_mse(model, data['train'], device, config['batch_size']),
        'test_mse': evaluate_mse(model, data['test'], device, config['batch_size']),
        'selection_validation_error': validation_history[best_epoch - 1],
    }
    upper, bound_details = compute_spectral_upper_bound(model)
    metrics['lipschitz_upper'] = upper
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    checkpoint_file = checkpoint_path(output_dir, config['n'], config['seed'])
    metadata = {
        'format_version': 3, 'method': 'fast-nn', 'config': config,
        'model_source': 'minimum_validation_loss', 'best_epoch': best_epoch,
        'epoch_numbering': '1-based',
        'selection_rule': 'original mean of shuffled validation-batch MSEs; earliest minimum',
        'validation_history': validation_history, 'online_training_history': online_history,
        'reported_error_definition': 'observation-weighted MSE of the restored best model',
        'metrics': metrics, 'spectral_bound_details': bound_details,
        'initialization_seed': config['seed'], 'initialization_state_sha256': initialization_hash,
        'training_shuffle': 'original shared global PyTorch RNG; no explicit generator',
        'model_state_sha256': model_state_sha256(state), 'checkpoint_file': checkpoint_file.name,
        'data_recipe': DATA_RECIPE, 'test_rng_state': test_state,
        'data_hashes': {split: {key: array_sha256(value) for key, value in arrays.items()}
                        for split, arrays in data.items()},
        'factor_loadings_sha256': array_sha256(factor_model.loadings),
        'unlabelled_input_sha256': array_sha256(unlabelled),
        'projection_algorithm': 'original scipy.sparse.linalg.eigsh(X.T @ X, r_bar, which=LM)',
        'projection_v0': None, 'projection_sign_fixing': False,
        'projection_sha256': array_sha256(dp_matrix), 'reconstruction_sha256': array_sha256(rs_matrix),
        'diagnostic_sample_size': 1000, 'diagnostic_input_sha256': array_sha256(diagnostic_x),
        'diagnostic_reconstruction_error': float(reconstruction_error),
        'penalty_weight': float(penalty_weight), 'learning_rate': 1e-3, 'scheduler_gamma': 0.995,
        'tau_schedule': 'original repeated subtraction from 20*hp_tau to hp_tau',
        'optimizer': 'torch.optim.Adam(model.parameters(), lr=1e-3), original defaults',
        'performance_columns': ['train_mse', 'test_mse', 'lipschitz_upper'],
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
    }
    checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state,
                'factor_loadings': torch.from_numpy(factor_model.loadings.copy()), **metadata}, checkpoint_file)
    checkpoint_file.with_suffix('.json').write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding='utf-8')
    perf_dir = output_dir / 'perf' if performance_dir is None else Path(performance_dir)
    perf_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(perf_dir / f'n{config["n"]}s{config["seed"]}.csv',
               [[metrics['train_mse'], metrics['test_mse'], upper]], delimiter=',', fmt='%.18e')
    print(f'Best epoch={best_epoch}; train MSE={metrics["train_mse"]:.8g}; '
          f'test MSE={metrics["test_mse"]:.8g}; spectral upper bound={upper:.8g}')
    print(f'Checkpoint saved: {checkpoint_file}')
    return metadata


def load_best_model(path):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint.get('data_recipe') != DATA_RECIPE or checkpoint['method'] != 'fast-nn':
        raise ValueError('Use a checkpoint generated by the paired minimal-revision training script.')
    state = checkpoint['model_state_dict']
    if model_state_sha256(state) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    model = build_model(checkpoint['config'], state['diversified_projection.weight'].numpy().T,
                        state['reconstruct.weight'].numpy().T)
    model.load_state_dict(state, strict=True)
    return model.eval().requires_grad_(False), checkpoint


def regenerate_test_data(checkpoint):
    config, state = checkpoint['config'], checkpoint['test_rng_state']
    loadings = checkpoint['factor_loadings'].numpy()
    if array_sha256(loadings) != checkpoint['factor_loadings_sha256']:
        raise ValueError('Factor-loading hash mismatch.')
    rng = np.random.RandomState(0)
    rng.set_state((state['algorithm'], np.asarray(state['keys'], dtype=np.uint32),
                   state['position'], state['has_gauss'], state['cached_gaussian']))
    n = config['n_test']
    factors = rng.uniform(-1, 1, n * config['r']).reshape(n, config['r'])
    errors = rng.uniform(-1, 1, n * config['p']).reshape(n, config['p'])
    observed = np.matmul(factors, loadings.T) + errors
    latent = np.concatenate([factors, errors[:, :config['s']]], 1)
    response = HierarchicalCompositionModels(config['hcm_id']).sample(latent)
    data = {'observed': observed, 'y': response + rng.normal(0, 0.0, (n, 1))}
    for key, value in data.items():
        if array_sha256(value) != checkpoint['data_hashes']['test'][key]:
            raise ValueError('Regenerated test data differ from the saved training record.')
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('n', 'm', 'p', 'r', 's', 'r_bar', 'width', 'depth', 'seed', 'batch_size', 'epochs', 'n_test'):
        parser.add_argument(f'--{name}', type=int, default=DEFAULT_CONFIG[name])
    parser.add_argument('--hcm_id', type=int, default=0)
    parser.add_argument('--hp_tau', type=float, default=DEFAULT_CONFIG['hp_tau'])
    parser.add_argument('--hp_lambda', type=float, default=DEFAULT_CONFIG['hp_lambda'],
                        help='Retained original argument; the training penalty is still 1.3*log(p)/n.')
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--record_dir', type=Path, default=None,
                        help='Optional original-style performance CSV directory.')
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    config = {key: value for key, value in vars(args).items()
              if key not in ('output_dir', 'record_dir', 'device')}
    run_experiment(config, args.output_dir, args.device, args.record_dir)


if __name__ == '__main__':
    main()
