"""Measure empirical smoothness of the saved FINAL RDNN."""
import os
os.environ['OMP_NUM_THREADS'] = '1'
import argparse
import json
import multiprocessing as mp
from pathlib import Path

import pandas as pd
import torch

from train_best import (
    BASE_DIR, SAMPLE_SIZES, checkpoint_path, file_sha256, load_saved_model,
    runtime_info, saved_test_grid, set_global_seed,
)


BETAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
MIN_DISTANCE = 1e-8


@torch.no_grad()
def sample_perturbations(center, generator, count=1000, scale=0.01, domain='box',
                         bounds=(0.0, 1.0), proposal_limit=1000000, statistics=None):
    """Keep drawing whole Gaussian vectors until exactly count valid pairs exist."""
    if domain not in ('box', 'unrestricted'):
        raise ValueError('domain must be box or unrestricted.')
    if count < 1 or scale <= 0 or proposal_limit < count:
        raise ValueError('Use a positive count/scale and a sufficient proposal limit.')
    center = center.detach().reshape(1, -1)
    lower, upper = bounds
    if domain == 'box' and not bool(((center >= lower) & (center <= upper)).all()):
        raise ValueError('A reference point lies outside the recorded input domain.')
    points, lengths = [], []
    used = proposed = 0
    counts = {'proposed': 0, 'outside_domain': 0, 'degenerate_distance': 0, 'used': 0}
    while used < count:
        if proposed >= proposal_limit:
            raise RuntimeError('Rejection proposal limit reached; adjust scale or proposal-limit.')
        size = min(count - used, proposal_limit - proposed)
        noise = torch.randn(size, center.shape[1], device=center.device,
                            dtype=center.dtype, generator=generator) * scale
        candidates = center + noise
        distances = torch.linalg.vector_norm(candidates - center, ord=2, dim=1)
        inside = (((candidates >= lower) & (candidates <= upper)).all(dim=1)
                  if domain == 'box' else torch.ones(size, dtype=torch.bool, device=center.device))
        nondegenerate = torch.isfinite(distances) & (distances > MIN_DISTANCE)
        valid = inside & nondegenerate
        points.append(candidates[valid])
        lengths.append(distances[valid])
        accepted = int(valid.sum().item())
        used += accepted
        proposed += size
        counts['proposed'] += size
        counts['outside_domain'] += int((~inside).sum().item())
        counts['degenerate_distance'] += int((inside & ~nondegenerate).sum().item())
        counts['used'] += accepted
    if statistics is not None:
        for key, value in counts.items():
            statistics[key] = statistics.get(key, 0) + value
    return torch.cat(points), torch.cat(lengths)


def evaluate_values_and_gradients(model, points, need_gradient, batch_size):
    """Bound evaluation memory while using the original float32 network."""
    values, gradients = [], []
    for start in range(0, len(points), batch_size):
        with torch.set_grad_enabled(need_gradient):
            x = points[start:start + batch_size].detach().requires_grad_(need_gradient)
            output = model(x).reshape(-1)
            if need_gradient:
                gradient = torch.autograd.grad(output.sum(), x, create_graph=False)[0]
                gradients.append(gradient.detach())
        values.append(output.detach())
    return torch.cat(values), torch.cat(gradients) if need_gradient else None


def estimate_holder_metrics(model, grid, sampling_seed, betas=BETAS, n_pick=100,
                            count=1000, scale=0.01, domain='box', bounds=(0.0, 1.0),
                            device='cpu', batch_size=2048, proposal_limit=1000000):
    betas = sorted(set(float(beta) for beta in betas))
    if not betas or any(not 0 < beta <= 2 for beta in betas):
        raise ValueError('Supported beta values lie in (0,2].')
    if n_pick < 1 or batch_size < 1 or len(grid) < 1:
        raise ValueError('Point counts and evaluation batch size must be positive.')
    device = torch.device(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(int(sampling_seed))
    grid = grid.to(device=device, dtype=torch.float32)
    indices = torch.randperm(len(grid), device=device, generator=generator)[:min(n_pick, len(grid))]
    centers = grid[indices]
    model = model.to(device).eval().requires_grad_(False)
    need_gradient = any(beta > 1 for beta in betas)
    pointwise = {beta: [] for beta in betas}
    statistics = {}
    for center in centers:
        points, distances = sample_perturbations(
            center, generator, count, scale, domain, bounds, proposal_limit, statistics
        )
        base_value, base_gradient = evaluate_values_and_gradients(
            model, center[None, :], need_gradient, batch_size
        )
        values, gradients = evaluate_values_and_gradients(model, points, need_gradient, batch_size)
        differences = torch.abs(values - base_value)
        if need_gradient:
            gradient_differences = torch.abs(gradients - base_gradient).amax(dim=1)
        for beta in betas:
            numerator = differences if beta <= 1 else gradient_differences
            exponent = beta if beta <= 1 else beta - 1
            pointwise[beta].append(float((numerator / distances.pow(exponent)).max().item()))
    metrics = {beta: max(values) for beta, values in pointwise.items()}
    return metrics, pointwise, indices.cpu(), statistics


def run_experiment(n, s, output_dir=BASE_DIR, betas=BETAS, n_pick=100, count=1000,
                   scale=0.01, domain='box', device=None, batch_size=2048, proposal_limit=1000000):
    path = checkpoint_path(output_dir, n, s)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_saved_model(path, device)
    if checkpoint['n'] != n or checkpoint['s'] != s:
        raise ValueError('Checkpoint identifiers do not match the requested experiment.')
    set_global_seed(checkpoint['run_seed'])
    grid, _ = saved_test_grid(checkpoint)
    config = checkpoint['input_domain']
    bounds = (config['lower'], config['upper'])
    sampling_seed = checkpoint['run_seed'] + 777777
    metrics, pointwise, indices, statistics = estimate_holder_metrics(
        model, grid, sampling_seed, betas, n_pick, count, scale, domain, bounds,
        device, batch_size, proposal_limit
    )
    shared = {
        'n': n, 's': s, 'run_seed': checkpoint['run_seed'],
        'checkpoint_file': path.name, 'model_state_sha256': checkpoint['model_state_sha256'],
        'model_source': checkpoint['model_source'], 'selected_epoch': checkpoint['selected_epoch'],
        'inference_mode': 'eval; dropout disabled', 'test_grid_sha256': checkpoint['data_hashes']['test_grid'],
        'selected_grid_indices': indices.tolist(), 'sampling_seed': sampling_seed,
        'perturbations_per_center': count, 'coordinate_gaussian_standard_deviation': scale,
        'input_domain': '[0,1]^2' if domain == 'box' else 'R^2',
        'domain_bounds': list(bounds) if domain == 'box' else None,
        'sampling_method': ('whole-vector Gaussian rejection on the input box; no projection'
                            if domain == 'box' else 'unrestricted Gaussian draws; only degenerate distances redrawn'),
        'sampling_counts': statistics, 'minimum_distance': MIN_DISTANCE,
        'proposal_limit_per_center': proposal_limit, 'evaluation_dtype': 'float32',
        'evaluation_batch_size': batch_size, 'input_distance_norm': 'Euclidean',
        'gradient_difference_norm': 'infinity',
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
        'shared_code_sha256': file_sha256(Path(__file__).with_name('train_best.py')),
    }
    for beta, value in metrics.items():
        output = Path(output_dir) / 'Holder' / f'beta{beta}' / f'n{n}s{s}.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([[n, beta, value]], columns=['n', 'beta_value', 'Holder_constant']).to_csv(output, index=False)
        record = {**shared, 'beta': beta, 'empirical_metric': value, 'pointwise_maxima': pointwise[beta],
                  'metric_type': 'function quotient' if beta <= 1 else 'autograd-gradient diagnostic'}
        output.with_suffix('.json').write_text(json.dumps(record, sort_keys=True, indent=2), encoding='utf-8')
    return metrics


def run_single_trial(arguments):
    metrics = run_experiment(**arguments)
    details = ' | '.join(f'beta={beta}: {value:.8g}' for beta, value in metrics.items())
    return f"[Done] n={arguments['n']}, s={arguments['s']} | {details}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, nargs='+', default=list(SAMPLE_SIZES))
    parser.add_argument('--s', type=int, nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--betas', type=float, nargs='+', default=list(BETAS))
    parser.add_argument('--n-pick', type=int, default=100, help='Number of distinct test-grid coordinates.')
    parser.add_argument('--trials', type=int, default=1000)
    parser.add_argument('--scale', type=float, default=0.01)
    parser.add_argument('--domain', choices=['box', 'unrestricted'], default='box')
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--proposal-limit', type=int, default=1000000)
    parser.add_argument('--processes', type=int, default=3)
    args = parser.parse_args()
    if args.processes < 1:
        raise ValueError('processes must be positive.')
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    tasks = [dict(n=n, s=s, output_dir=args.output_dir, betas=args.betas, n_pick=args.n_pick,
                  count=args.trials, scale=args.scale, domain=args.domain, device=args.device,
                  batch_size=args.batch_size, proposal_limit=args.proposal_limit)
             for n in args.n for s in repetitions]
    mp.set_start_method('spawn', force=True)
    print(f'Starting {len(tasks)} saved-model evaluations with {args.processes} processes...')
    with mp.Pool(processes=args.processes) as pool:
        for i, result in enumerate(pool.imap_unordered(run_single_trial, tasks)):
            print(f'Progress: {i + 1}/{len(tasks)} - {result}')
    print('All empirical-metric computations finished.')


if __name__ == '__main__':
    main()
