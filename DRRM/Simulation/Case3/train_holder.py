"""Evaluate saved Case 3 validation winners without retraining."""
from train_best import (
    DEFAULT_DATA_DIR, DEFAULT_RESULTS_DIR, FEATURE_RANGES, N_VALUES, checkpoint_path,
    configure_determinism, file_sha256, load_best_model, read_data,
    resolve_device, runtime_info,
)

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch


BETAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
BASE_SEED = 42
MIN_DISTANCE = 1e-10


def feature_bounds(device):
    """Per-feature lower and upper bounds implied by the data generator."""
    lows = torch.tensor([lo for lo, _ in FEATURE_RANGES], dtype=torch.float64, device=device)
    highs = torch.tensor([hi for _, hi in FEATURE_RANGES], dtype=torch.float64, device=device)
    return lows, highs


def values_and_gradients(model, inputs, need_gradient):
    if not need_gradient:
        with torch.no_grad():
            return model(inputs).reshape(-1), None
    with torch.enable_grad():
        inputs = inputs.detach().requires_grad_(True)
        values = model(inputs).reshape(-1)
        gradients = torch.autograd.grad(values.sum(), inputs)[0]
    return values.detach(), gradients.detach()


def allocate_trials(n_trials, n_scales):
    """Split the total accepted count per center across the requested scales."""
    if n_trials < 1 or n_scales < 1:
        raise ValueError('The trial count and number of scales must be positive.')
    quotient, remainder = divmod(int(n_trials), int(n_scales))
    return [quotient + int(index < remainder) for index in range(n_scales)]


def sample_valid_perturbations(center, n_samples, scale, generator, sampling_stats=None):
    """Replace rejected proposals until exactly n_samples valid points are collected.

    valid_proposal_count includes surplus accepted candidates in the final batch;
    used_perturbation_count counts only the points returned for metric evaluation.
    """
    if n_samples < 1 or not np.isfinite(scale) or scale <= 0:
        raise ValueError('The sample count and Gaussian scale must be positive.')

    lows, highs = feature_bounds(center.device)
    if (not bool(torch.isfinite(center).all())
            or not bool(((center >= lows) & (center <= highs)).all())):
        raise ValueError('Test centers must be finite and inside the data-generator support box.')
    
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
        in_domain = ((candidates >= lows) & (candidates <= highs)).all(dim=1)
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


def estimate_empirical_metrics(model, centers, betas=BETAS, n_trials=1000,
                               perturb_scales=(0.01,), perturbation_seed=42,
                               device='cpu', sampling_stats=None):
    """Use exactly n_trials accepted points per center for all beta values together."""
    betas = sorted(set(float(beta) for beta in betas))
    if not betas or any(not 0 < beta <= 2 for beta in betas):
        raise ValueError('Provide beta values in (0, 2].')
    scales = tuple(float(scale) for scale in perturb_scales)
    if n_trials < 1 or not scales or any(not np.isfinite(scale) or scale <= 0 for scale in scales):
        raise ValueError('n_trials and perturbation scales must be positive.')
    quotas = allocate_trials(n_trials, len(scales))
    device = torch.device(device)
    model = model.to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    centers = torch.as_tensor(centers, dtype=torch.float64, device=device)
    generator = torch.Generator(device='cpu').manual_seed(int(perturbation_seed))
    need_gradient = any(beta > 1 for beta in betas)
    local_maxima = {beta: np.zeros(len(centers), dtype=np.float64) for beta in betas}
    valid_pair_count = 0

    for index in range(len(centers)):
        center = centers[index:index + 1]
        base_value, base_gradient = values_and_gradients(model, center, need_gradient)
        for scale, quota in zip(scales, quotas):
            if quota == 0:
                continue
            candidates, distances = sample_valid_perturbations(
                center, quota, scale, generator, sampling_stats
            )
            valid_pair_count += len(candidates)
            values, gradients = values_and_gradients(model, candidates, need_gradient)
            function_difference = (values - base_value).abs()
            if need_gradient:
                gradient_difference = (gradients - base_gradient).abs().amax(dim=1)
            for beta in betas:
                numerator = function_difference if beta <= 1 else gradient_difference
                exponent = beta if beta <= 1 else beta - 1
                maximum = (numerator / distances.pow(exponent)).max().item()
                local_maxima[beta][index] = max(local_maxima[beta][index], maximum)
        if (index + 1) % 50 == 0:
            print(f'Processed {index + 1}/{len(centers)} test centers')

    results = {beta: float(values.max()) for beta, values in local_maxima.items()}
    return results, local_maxima, valid_pair_count


def metric_type(beta):
    if beta == 1:
        return 'sampled_lipschitz_lower_bound'
    if beta < 1:
        return 'sampled_function_holder_quotient'
    return 'sampled_autograd_gradient_quotient'

def beta_directory_name(beta):
    """Directory token used for one beta value, e.g. beta1.0, beta0.5, beta0.25."""
    return f'beta{beta}'

def support_box_description():
    """Readable description of the per-feature support box."""
    return ', '.join(
        f'feature_{i + 1} in [{lo:g}, {hi:g}]'
        for i, (lo, hi) in enumerate(FEATURE_RANGES)
    )

def run_experiment(n_train, m_train, repeat, net_id=3, betas=BETAS,
                   data_dir=DEFAULT_DATA_DIR, results_dir=DEFAULT_RESULTS_DIR,
                   test_fraction=0.05, n_trials=1000, perturb_scales=(0.01,),
                   base_seed=BASE_SEED, device='cpu'):
    """Load the exact selected state and the exact test CSV recorded during training."""
    configure_determinism(base_seed)
    device = resolve_device(device)
    path = checkpoint_path(results_dir, n_train, m_train, repeat, net_id)
    model, checkpoint = load_best_model(path)
    for key, expected in [('n_train', n_train), ('m_train', m_train),
                          ('repeat', repeat), ('net_id', net_id)]:
        if checkpoint[key] != expected:
            raise ValueError(f'Checkpoint identifier mismatch: {key}.')
    test_path = Path(data_dir) / 'test_data' / f's{repeat}.csv'
    if file_sha256(test_path) != checkpoint['data_files']['test']['sha256']:
        raise ValueError('Test CSV differs from the file recorded in the checkpoint.')
    test_inputs, _ = read_data(test_path)
    if not 0 < test_fraction <= 1:
        raise ValueError('Test centers must be finite and inside the data-generator support box.')
    sample_count = max(1, int(len(test_inputs) * test_fraction))
    seeds = np.random.SeedSequence([int(base_seed), int(n_train), int(m_train),
                                    int(repeat)]).generate_state(2)
    point_seed, perturbation_seed = (int(value) for value in seeds)
    indices = np.random.default_rng(point_seed).choice(
        len(test_inputs), sample_count, replace=False
    )
    perturb_scales = tuple(float(scale) for scale in perturb_scales)
    sampling_stats = {}
    metrics, local_maxima, valid_pair_count = estimate_empirical_metrics(
        model, test_inputs[indices], betas, n_trials, perturb_scales,
        perturbation_seed, device, sampling_stats
    )
    saved_paths = []
    for beta, value in metrics.items():
        record = {
            'beta': beta, 'empirical_metric': value,
            'best_epoch': checkpoint['best_epoch'],
            'n_train': n_train, 'm_train': m_train, 'repeat': repeat,
            'net_id': net_id, 'metric_type': metric_type(beta),
            'model_state_sha256': checkpoint['model_state_sha256'],
        }
        metadata = {
            'model_source': checkpoint['model_source'],
            'checkpoint_file': path.name,
            'model_state_sha256': checkpoint['model_state_sha256'],
            'model_config': checkpoint['model_config'],
            'best_epoch': checkpoint['best_epoch'],
            'epoch_numbering': '1-based',
            'training_seed': checkpoint['training_seed'],
            'training_script_sha256': checkpoint['script_sha256'],
            'n_train': int(n_train), 'm_train': int(m_train),
            'repeat': int(repeat), 'net_id': int(net_id),
            'input_domain': [[float(lo), float(hi)] for lo, hi in FEATURE_RANGES],
            'support_box_description': support_box_description(),
            'preprocessing': checkpoint['preprocessing'],
            'test_file': checkpoint['data_files']['test'],
            'test_fraction': float(test_fraction),
            'selected_test_indices': indices.tolist(),
            'base_seed': int(base_seed),
            'point_seed': point_seed,
            'perturbation_seed': perturbation_seed,
            'n_trials_per_test_point': int(n_trials),
            'accepted_perturbations_per_scale': allocate_trials(
                n_trials, len(perturb_scales)),
            'perturb_scales': [float(scale) for scale in perturb_scales],
            'perturbation_distribution': ('Gaussian conditioned on the per-feature data-generator support box '
                                             'and distance > minimum_actual_distance'),
            'sampling_method': 'rejection_sampling_without_projection',
            'sampling_counts': sampling_stats,
            'acceptance_rate': (sampling_stats['valid_proposal_count']
                                / sampling_stats['proposal_count']),
            'minimum_actual_distance': MIN_DISTANCE,
            'valid_pair_count': valid_pair_count,
            'input_distance_norm': 'Euclidean',
            'gradient_difference_norm': 'infinity',
            'beta_above_one_interpretation': ('sampled autograd diagnostic; '
                                              'no C^beta certificate'),
            'relu_derivative_at_zero': 0.0,
            'evaluation_dtype': 'float64',
            'beta': float(beta),
            'metrics': [record],
            'pointwise_maxima': {str(beta): local_maxima[beta].tolist()},
            'environment': runtime_info(device),
            'script_sha256': file_sha256(__file__),
            'shared_code_sha256': file_sha256(
                Path(__file__).with_name('train_best.py')),
        }
        beta_dir = Path(results_dir) / 'Holder' / beta_directory_name(beta)
        beta_dir.mkdir(parents=True, exist_ok=True)
        output = beta_dir / f'n{n_train}m{m_train}s{repeat}.csv'
        pd.DataFrame([record]).to_csv(output, index=False, float_format='%.17g')
        output.with_suffix('.json').write_text(
            json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8'
        )
        saved_paths.append(output)
        print(f'n={n_train}, m={m_train}, repeat={repeat}, net={net_id}, '
              f'beta={beta}: epoch {checkpoint["best_epoch"]}, '
              f'metric={value:.10g}')
        print(f'Empirical metric saved: {output}')

    return saved_paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--results-dir', type=Path, default=DEFAULT_RESULTS_DIR,
                        help='Parent directory of checkpoint and Holder_resampling.')
    parser.add_argument('--n-values', type=int, nargs='+', default=N_VALUES)
    parser.add_argument('--m', type=int, default=20)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--net-id', type=int, choices=[3], default=3)
    parser.add_argument('--betas', type=float, nargs='+', default=BETAS)
    parser.add_argument('--test-fraction', type=float, default=0.05)
    parser.add_argument('--trials', type=int, default=1000,
                        help='Total accepted perturbations per test center across all scales.')
    parser.add_argument('--scales', type=float, nargs='+', default=[0.01],
                        help='Gaussian standard deviations; the total quota is split evenly.')
    parser.add_argument('--base-seed', type=int, default=BASE_SEED)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()
    if any(beta > 1 for beta in args.betas):
        print('For beta > 1, results are sampled gradient diagnostics; '
              'ReLU networks need not have classical C^beta regularity.')
    for n_train in args.n_values:
        for repeat in range(args.repeats):
            run_experiment(
                n_train, args.m, repeat, args.net_id, args.betas,
                args.data_dir, args.results_dir, args.test_fraction, args.trials,
                args.scales, args.base_seed, args.device
            )


if __name__ == '__main__':
    main()
