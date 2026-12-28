"""Evaluate saved ReQU models using rejection-sampled Gaussian perturbations."""
import copy
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn


BASE_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = BASE_DIR / 'checkpoints'
RESULTS_DIR = BASE_DIR / 'Holder'
BASE_SEED = 42
SAMPLE_SIZES = [100, 141, 200, 284, 403, 572, 812, 1153, 1637, 2325, 3302, 4690, 6660, 9461, 10000]
BETAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
# Evaluate the first 20 matching checkpoints; training produces 50 by default.
N_REPEATS = 50
N_TEST_POINTS = 500
# Total accepted perturbations per test center, shared across all scales.
N_PERTURBATIONS = 1000
EPSILON_SCALES = (0.01,)  # Gaussian proposal standard deviation per coordinate (variance 0.0001).
MIN_DISTANCE = 1e-10


def configure_determinism():
    """Use deterministic CPU operations and separately seeded local samplers."""
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


class ReQU(nn.Module):
    def forward(self, x):
        return torch.relu(x).square()


class ReQUNet(nn.Module):
    """Match the training architecture; overwrite all parameters from a checkpoint."""

    def __init__(self, input_dim=2, hidden_width=16, output_dim=1):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, hidden_width)
        self.fc2 = nn.Linear(hidden_width, hidden_width)
        self.fc3 = nn.Linear(hidden_width, hidden_width)
        self.fc4 = nn.Linear(hidden_width, output_dim)
        self.requ = ReQU()

    def forward(self, x):
        x = self.requ(self.fc1(x))
        x = self.requ(self.fc2(x))
        x = self.requ(self.fc3(x))
        return self.fc4(x)


def model_state_sha256(state_dict):
    """Use the same original-state fingerprint algorithm as requ_train.py."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        descriptor = f"{name}|{tensor.dtype}|{tuple(tensor.shape)}\n"
        digest.update(descriptor.encode('utf-8'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def load_final_model(checkpoint_path):
    """Load the final state; never replace a missing checkpoint by retraining."""
    checkpoint_path = Path(checkpoint_path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"Final checkpoint not found: {checkpoint_path}. Run requ_train.py first."
        )
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
    if checkpoint.get('model_source') != 'final_epoch':
        raise ValueError('Expected a final_epoch checkpoint saved by requ_train.py.')
    state = checkpoint['model_state_dict']
    if model_state_sha256(state) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint weights do not match the recorded model hash.')

    model = ReQUNet(**checkpoint['model_config'])
    model.load_state_dict(state, strict=True)
    # Casting float32 weights to float64 preserves their values for evaluation.
    model = model.cpu().double().eval()
    model.requires_grad_(False)
    return model, checkpoint


def generate_test_points(grid_size=500):
    """Recreate the training script's fixed test coordinates, then cast to float64."""
    axis = np.linspace(0, 1, grid_size)
    xx, yy = np.meshgrid(axis, axis)
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    return torch.tensor(points, dtype=torch.float32).double()


def generate_multi_indices(p_dim, k):
    if k == 0:
        return [(0,) * p_dim]
    return [tuple(int(j == coordinate) for j in range(p_dim))
            for coordinate in range(p_dim)]


def compute_mixed_derivative(model, x, alpha):
    """Evaluate function values or, for beta>1, first partial derivatives."""
    if sum(alpha) == 0:
        with torch.no_grad():
            return model(x).reshape(-1)
    x = x.detach().clone().requires_grad_(True)
    output = model(x).reshape(-1)
    gradient = torch.autograd.grad(output.sum(), x)[0]
    coordinate = alpha.index(1)
    return gradient[:, coordinate].detach()


def allocate_perturbations(n_perturbations, n_scales):
    """Allocate the total number of accepted points across perturbation scales."""
    if n_perturbations < 1 or n_scales < 1:
        raise ValueError('The perturbation count and number of scales must be positive.')
    quotient, remainder = divmod(int(n_perturbations), int(n_scales))
    return [quotient + int(index < remainder) for index in range(n_scales)]


def sample_valid_perturbations(x0, n_samples, epsilon, generator, sampling_stats=None):
    """Collect exactly n_samples valid Gaussian proposals without projection.

    Rejected proposals do not count toward the quota. valid_proposal_count
    includes surplus valid proposals in the last batch; used_perturbation_count
    counts only the points returned for metric evaluation.
    """
    if n_samples < 1 or not np.isfinite(epsilon) or epsilon <= 0:
        raise ValueError('The sample count and perturbation scale must be positive.')
    if not bool(torch.isfinite(x0).all()) or not bool(((x0 >= 0) & (x0 <= 1)).all()):
        raise ValueError('Test centers must have finite coordinates in [0,1].')
    samples, distances_kept = [], []
    accepted, proposed = 0, 0
    # Default two-dimensional scales have ample acceptance, even at corners.
    # Fail explicitly for unsuitable custom settings instead of returning fewer points.
    proposal_limit = max(10000, 1000 * n_samples)
    while accepted < n_samples:
        if proposed >= proposal_limit:
            raise RuntimeError('Rejection sampling exhausted its proposal budget. '
                               'Check the perturbation scale and minimum distance.')
        batch_size = min(max(32, n_samples - accepted), proposal_limit - proposed)
        noise = torch.randn(
            batch_size, x0.shape[1], dtype=torch.float64,
            device='cpu', generator=generator
        ).to(x0.device) * float(epsilon)
        candidates = x0 + noise
        in_domain = ((candidates >= 0.0) & (candidates <= 1.0)).all(dim=1)
        distances = torch.linalg.vector_norm(candidates - x0, dim=1)
        valid = in_domain & (distances > MIN_DISTANCE)
        count_valid = int(valid.sum().item())
        take = min(count_valid, n_samples - accepted)
        if take:
            samples.append(candidates[valid][:take])
            distances_kept.append(distances[valid][:take])
        proposed += batch_size
        accepted += take
        if sampling_stats is not None:
            counts = {
                'proposal_count': batch_size,
                'valid_proposal_count': count_valid,
                'used_perturbation_count': take,
                'out_of_domain_count': int((~in_domain).sum().item()),
                'too_close_count': int((in_domain & (distances <= MIN_DISTANCE)).sum().item()),
            }
            for key, value in counts.items():
                sampling_stats[key] = sampling_stats.get(key, 0) + value
    return torch.cat(samples, dim=0), torch.cat(distances_kept, dim=0)


def compute_holder_constant_point(model, x0, beta, n_perturbations=1000,
                                  epsilon_range=None, generator=None, sampling_stats=None):
    """Maximize ratios using n_perturbations accepted points across all scales."""
    if not 0 < beta <= 2:
        raise ValueError('Supported range: 0 < beta <= 2. Use beta=1 for Lipschitz.')
    if epsilon_range is None:
        epsilon_range = EPSILON_SCALES
    epsilon_range = tuple(float(value) for value in epsilon_range)
    quotas = allocate_perturbations(n_perturbations, len(epsilon_range))
    if generator is None:
        generator = torch.Generator(device='cpu').manual_seed(BASE_SEED)

    k, exponent = (0, float(beta)) if beta <= 1 else (1, float(beta) - 1)
    indices = generate_multi_indices(x0.shape[1], k)
    base_values = {alpha: compute_mixed_derivative(model, x0, alpha)
                   for alpha in indices}
    maximum = 0.0
    for epsilon, quota in zip(epsilon_range, quotas):
        if quota == 0:
            continue
        # Acceptance depends only on the center and noise, never on beta or model values.
        x_valid, distances = sample_valid_perturbations(
            x0, quota, epsilon, generator, sampling_stats
        )
        denominator = distances.pow(exponent)
        for alpha in indices:
            numerator = (compute_mixed_derivative(model, x_valid, alpha)
                         - base_values[alpha]).abs()
            maximum = max(maximum, (numerator / denominator).max().item())
    return float(maximum)


def select_test_indices(n_available, n_test_points, point_seed):
    rng = np.random.default_rng(int(point_seed))
    return rng.choice(n_available, min(n_test_points, n_available), replace=False)


def compute_holder_constant(model, test_points, beta, n_test_points=500,
                            n_perturbations=1000, epsilon_range=None,
                            point_seed=42, perturbation_seed=43,
                            selected_indices=None, sampling_stats=None):
    """Return the mean, standard deviation, array, and maximum of local maxima.

    The final value, max_holder, is the main empirical proxy. Fixed local
    seeds make sampling independent of call order and global RNG history.
    n_perturbations is the total accepted count per center, not per scale.
    """
    configure_determinism()
    eval_model = copy.deepcopy(model).cpu().double().eval()
    eval_model.requires_grad_(False)
    points = test_points.detach().cpu().double()
    if selected_indices is None:
        selected_indices = select_test_indices(len(points), n_test_points, point_seed)
    selected = points[torch.as_tensor(selected_indices, dtype=torch.long)]
    generator = torch.Generator(device='cpu').manual_seed(int(perturbation_seed))

    values = []
    for index, x0 in enumerate(selected):
        values.append(compute_holder_constant_point(
            eval_model, x0.unsqueeze(0), beta, n_perturbations,
            epsilon_range, generator=generator, sampling_stats=sampling_stats
        ))
        if (index + 1) % 20 == 0:
            print(f'Processed {index + 1}/{len(selected)} test points')
    values = np.asarray(values, dtype=np.float64)
    return float(values.mean()), float(values.std()), values, float(values.max())


def runtime_info():
    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'torch': str(torch.__version__),
        'numpy': str(np.__version__),
        'device': 'cpu',
        'dtype': 'float64',
        'torch_threads': torch.get_num_threads(),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
    }


def save_results_to_csv(avg_holder, max_holder, sample_size, beta, n_repeat,
                        metadata, output_dir=None):
    """Save four columns; max_holder is column 4, with no spectral-bound column."""
    output_dir = RESULTS_DIR if output_dir is None else Path(output_dir)
    beta_dir = output_dir / f'beta{beta:.2f}'
    beta_dir.mkdir(parents=True, exist_ok=True)
    path = beta_dir / f'n{sample_size}s{n_repeat}.csv'
    np.savetxt(
        path, [[sample_size, beta, avg_holder, max_holder]], delimiter=',',
        fmt=['%d', '%.2f', '%.18e', '%.18e']
    )
    path.with_suffix('.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
        encoding='utf-8'
    )
    return path


def run_single_experiment(sample_size, beta, n_repeat, n_test_points=500,
                          n_perturbations=1000, epsilon_range=None,
                          base_seed=BASE_SEED, checkpoint_dir=None,
                          output_dir=None, grid_size=None):
    """Load the requested final state, then compute and save empirical proxies."""
    configure_determinism()
    checkpoint_dir = CHECKPOINTS_DIR if checkpoint_dir is None else Path(checkpoint_dir)
    checkpoint_path = checkpoint_dir / f'n{sample_size}s{n_repeat}_final.pt'
    model, checkpoint = load_final_model(checkpoint_path)
    if checkpoint['sample_size'] != sample_size or checkpoint['repeat'] != n_repeat:
        raise ValueError('Checkpoint sample size or repeat ID does not match the request.')
    if grid_size is None:
        grid_size = int(checkpoint['test_grid_size'])
    if epsilon_range is None:
        epsilon_range = EPSILON_SCALES
    epsilon_range = tuple(float(value) for value in epsilon_range)

    # Derive stable seeds from run identifiers, deliberately excluding beta.
    # This gives every beta the same base points and perturbation stream.
    seed_values = np.random.SeedSequence(
        [int(base_seed), int(sample_size), int(n_repeat)]
    ).generate_state(2)
    point_seed, perturbation_seed = (int(value) for value in seed_values)
    test_points = generate_test_points(grid_size)
    selected_indices = select_test_indices(len(test_points), n_test_points, point_seed)
    sampling_stats = {}
    avg_holder, std_holder, pointwise_values, max_holder = compute_holder_constant(
        model, test_points, beta, n_test_points=n_test_points,
        n_perturbations=n_perturbations, epsilon_range=epsilon_range,
        point_seed=point_seed, perturbation_seed=perturbation_seed,
        selected_indices=selected_indices, sampling_stats=sampling_stats
    )
    metadata = {
        'model_source': 'final_epoch',
        'checkpoint_file': checkpoint_path.name,
        'model_state_sha256': checkpoint['model_state_sha256'],
        'training_seed': checkpoint['seed'],
        'training_epochs': checkpoint['epochs'],
        'sample_size': int(sample_size),
        'repeat': int(n_repeat),
        'beta': float(beta),
        'metric_type': ('function_difference' if beta <= 1
                        else 'first_partial_derivative_difference'),
        'distance_exponent': float(beta if beta <= 1 else beta - 1),
        'base_seed': int(base_seed),
        'point_seed': point_seed,
        'perturbation_seed': perturbation_seed,
        'input_domain': checkpoint['input_domain'],
        'test_grid_size': int(grid_size),
        'n_test_points': len(selected_indices),
        'n_perturbations_per_test_point': int(n_perturbations),
        'accepted_perturbations_per_scale': allocate_perturbations(
            n_perturbations, len(epsilon_range)
        ),
        'epsilon_scales': list(epsilon_range),
        'perturbation_distribution': 'Gaussian conditioned on [0,1]^2 and distance > minimum_actual_distance',
        'sampling_method': 'rejection_sampling_without_projection',
        'sampling_counts': sampling_stats,
        'acceptance_rate': (sampling_stats['valid_proposal_count']
                            / sampling_stats['proposal_count']),
        'minimum_actual_distance': MIN_DISTANCE,
        'selected_test_indices': selected_indices.tolist(),
        'pointwise_maxima': pointwise_values.tolist(),
        'avg_holder': avg_holder,
        'std_holder': std_holder,
        'max_holder': max_holder,
        'csv_columns': ['sample_size', 'beta', 'avg_holder', 'max_holder'],
        'environment': runtime_info(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    path = save_results_to_csv(
        avg_holder, max_holder, sample_size, beta, n_repeat, metadata, output_dir
    )
    print(f'n={sample_size}, repeat={n_repeat}, beta={beta}: '
          f'max_holder={max_holder:.10g}, avg_holder={avg_holder:.10g}')
    print(f"Model hash: {metadata['model_state_sha256'][:16]}; saved: {path}")
    return avg_holder, max_holder


def main():
    for sample_size in SAMPLE_SIZES:
        for repeat in range(1, N_REPEATS + 1):
            for beta in BETAS:
                run_single_experiment(
                    sample_size, beta, repeat,
                    n_test_points=N_TEST_POINTS, n_perturbations=N_PERTURBATIONS,
                    epsilon_range=EPSILON_SCALES, base_seed=BASE_SEED
                )


if __name__ == '__main__':
    main()
