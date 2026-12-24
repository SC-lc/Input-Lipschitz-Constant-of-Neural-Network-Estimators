"""Evaluate empirical smoothness of the saved FINAL BDDNet."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_best import (
    BASE_DIR, CAND_N, checkpoint_path, file_sha256, load_saved_model,
    regenerate_test_data, runtime_info, setup_seed,
)


BETAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
MIN_DISTANCE = 1e-12


def sample_perturbations(center, rng, count=1000, scale=0.01, domain='box',
                         bounds=(-1.0, 1.0), proposal_limit=1000000, statistics=None):
    """Reject invalid whole vectors and keep drawing until count pairs exist."""
    if domain not in ('box', 'unrestricted'):
        raise ValueError('domain must be box or unrestricted.')
    if count < 1 or scale <= 0 or not np.isfinite(scale) or proposal_limit < count:
        raise ValueError('Use a positive count/scale and a sufficient proposal limit.')
    center = np.asarray(center, dtype=np.float32).reshape(1, -1)
    lower, upper = bounds
    if domain == 'box' and not ((center >= lower) & (center <= upper)).all():
        raise ValueError('A selected test center lies outside the recorded input domain.')
    points, lengths = [], []
    used = proposed = 0
    counts = {'proposed': 0, 'outside_domain': 0, 'degenerate_distance': 0, 'used': 0}
    while used < count:
        if proposed >= proposal_limit:
            raise RuntimeError('Rejection proposal limit reached; adjust scale or proposal-limit.')
        size = min(count - used, proposal_limit - proposed)
        delta = rng.normal(0.0, scale, size=(size, center.shape[1])).astype(np.float32)
        candidates = center + delta
        distances = np.linalg.norm(candidates - center, axis=1)
        inside = (np.all((candidates >= lower) & (candidates <= upper), axis=1)
                  if domain == 'box' else np.ones(size, dtype=bool))
        nondegenerate = np.isfinite(distances) & (distances > MIN_DISTANCE)
        valid = inside & nondegenerate
        points.append(candidates[valid])
        lengths.append(distances[valid])
        accepted = int(valid.sum())
        used += accepted
        proposed += size
        counts['proposed'] += size
        counts['outside_domain'] += int((~inside).sum())
        counts['degenerate_distance'] += int((inside & ~nondegenerate).sum())
        counts['used'] += accepted
    if statistics is not None:
        for key, value in counts.items():
            statistics[key] = statistics.get(key, 0) + value
    return np.concatenate(points, axis=0), np.concatenate(lengths, axis=0)


def evaluate_values_and_gradients(model, points, need_gradient, device, batch_size):
    """Evaluate raw network values and, when requested, first input derivatives."""
    values, gradients = [], []
    for start in range(0, len(points), batch_size):
        x = torch.from_numpy(points[start:start + batch_size]).to(device)
        with torch.set_grad_enabled(need_gradient):
            x = x.detach().requires_grad_(need_gradient)
            output = model(x).reshape(-1)
            if need_gradient:
                gradient = torch.autograd.grad(output.sum(), x, create_graph=False)[0]
                gradients.append(gradient.detach())
        values.append(output.detach())
    return torch.cat(values), torch.cat(gradients) if need_gradient else None


def estimate_holder_metrics(model, x_test, seed, betas=BETAS, num_base_points=1000,
                            count=1000, scale=0.01, domain='box', bounds=(-1.0, 1.0),
                            device='cpu', batch_size=2048, proposal_limit=1000000):
    betas = sorted(set(float(beta) for beta in betas))
    if not betas or any(not 0 < beta <= 2 for beta in betas):
        raise ValueError('Supported beta values lie in (0,2].')
    if num_base_points < 1 or batch_size < 1 or len(x_test) < 1:
        raise ValueError('Point counts and evaluation batch size must be positive.')
    # Retain the original sampling seed and selection rule for test centers.
    rng = np.random.default_rng(int(seed) + 999)
    indices = rng.choice(len(x_test), size=min(num_base_points, len(x_test)), replace=False)
    centers = x_test[indices].astype(np.float32)
    model = model.to(device).eval().requires_grad_(False)
    need_gradient = any(beta > 1 for beta in betas)
    pointwise = {beta: [] for beta in betas}
    statistics = {}
    for index, center in enumerate(centers):
        points, distances = sample_perturbations(
            center, rng, count, scale, domain, bounds, proposal_limit, statistics
        )
        base_value, base_gradient = evaluate_values_and_gradients(
            model, center[None, :], need_gradient, device, batch_size
        )
        values, gradients = evaluate_values_and_gradients(model, points, need_gradient, device, batch_size)
        differences = torch.abs(values - base_value)
        if need_gradient:
            gradient_differences = torch.abs(gradients - base_gradient).amax(dim=1)
        distances_t = torch.from_numpy(distances).to(device)
        for beta in betas:
            numerator = differences if beta <= 1 else gradient_differences
            exponent = beta if beta <= 1 else beta - 1
            pointwise[beta].append(float((numerator / distances_t.pow(exponent)).max().item()))
        if (index + 1) % 100 == 0:
            print(f'Processed {index + 1}/{len(centers)} test centers')
    return {beta: max(values) for beta, values in pointwise.items()}, pointwise, indices, statistics


def run_experiment(n, s, output_dir=BASE_DIR, betas=BETAS, num_base_points=1000,
                   count=1000, scale=0.01, domain='box', device=None,
                   batch_size=2048, proposal_limit=1000000):
    path = checkpoint_path(output_dir, n, s)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_saved_model(path, device)
    if checkpoint['n'] != n or checkpoint['s'] != s:
        raise ValueError('Checkpoint identifiers do not match the requested experiment.')
    setup_seed(checkpoint['run_seed'])
    x_test, _ = regenerate_test_data(checkpoint)
    a = checkpoint['data_config']['a']
    bounds = (-a, a)
    metrics, pointwise, indices, statistics = estimate_holder_metrics(
        model, x_test, checkpoint['run_seed'], betas, num_base_points, count, scale,
        domain, bounds, device, batch_size, proposal_limit
    )
    shared = {
        'n': n, 's': s, 'run_seed': checkpoint['run_seed'],
        'checkpoint_file': path.name, 'model_state_sha256': checkpoint['model_state_sha256'],
        'model_source': checkpoint['model_source'], 'selected_epoch': checkpoint['selected_epoch'],
        'test_input_sha256': checkpoint['data_hashes']['test']['x'],
        'selected_test_indices': indices.tolist(), 'sampling_seed': checkpoint['run_seed'] + 999,
        'perturbations_per_center': count, 'coordinate_gaussian_standard_deviation': scale,
        'input_domain': '[-A,A]^DIM' if domain == 'box' else 'R^DIM',
        'input_dimension': checkpoint['data_config']['dim'],
        'domain_bounds': list(bounds) if domain == 'box' else None,
        'sampling_method': ('whole-vector Gaussian rejection on the saved input box; no projection'
                            if domain == 'box' else 'unrestricted Gaussian draws; only degenerate distances redrawn'),
        'sampling_counts': statistics, 'minimum_distance': MIN_DISTANCE,
        'proposal_limit_per_center': proposal_limit, 'evaluation_dtype': 'float32',
        'evaluation_batch_size': batch_size, 'estimator': 'raw BDDNet log-density-ratio output',
        'input_distance_norm': 'Euclidean', 'gradient_difference_norm': 'infinity',
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
        'shared_code_sha256': file_sha256(Path(__file__).with_name('train_best.py')),
    }
    for beta, value in metrics.items():
        output = Path(output_dir) / 'Holder' / f'beta{beta}' / f'n{n}s{s}.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([[n, beta, value]], columns=['sample_size', 'beta', 'Holder_constant']).to_csv(output, index=False)
        record = {**shared, 'beta': beta, 'empirical_metric': value, 'pointwise_maxima': pointwise[beta],
                  'metric_type': 'function quotient' if beta <= 1 else 'autograd-gradient diagnostic'}
        output.with_suffix('.json').write_text(json.dumps(record, sort_keys=True, indent=2), encoding='utf-8')
        print(f'n={n}, s={s}, beta={beta}: empirical metric={value:.8g}')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, nargs='+', default=list(CAND_N))
    parser.add_argument('--s', type=int, nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=50, help='Original holder default: repetitions 1..50.')
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--betas', type=float, nargs='+', default=list(BETAS))
    parser.add_argument('--num-base-points', type=int, default=1000)
    parser.add_argument('--trials', type=int, default=1000)
    parser.add_argument('--scale', type=float, default=0.01)
    parser.add_argument('--domain', choices=['box', 'unrestricted'], default='box')
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--proposal-limit', type=int, default=1000000)
    args = parser.parse_args()
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    for n in args.n:
        for s in repetitions:
            run_experiment(n, s, args.output_dir, args.betas, args.num_base_points,
                           args.trials, args.scale, args.domain, args.device,
                           args.batch_size, args.proposal_limit)


if __name__ == '__main__':
    main()
