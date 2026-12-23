"""Evaluate empirical smoothness of the saved FINAL AdaptiveDNN."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from train_best import (
    BASE_DIR, Config, checkpoint_path, file_sha256, load_saved_model,
    regenerate_test_data, runtime_info, set_global_seed,
)


BETAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
MIN_DISTANCE = 1e-12


def sample_perturbations(center, rng, count=1000, scale=0.01, domain='box',
                         proposal_limit=1000000, statistics=None):
    """Redraw invalid whole vectors, without modifying accepted coordinates."""
    if domain not in ('box', 'unrestricted'):
        raise ValueError('domain must be box or unrestricted.')
    if count < 1 or scale <= 0 or not np.isfinite(scale) or proposal_limit < count:
        raise ValueError('Use a positive count/scale and a sufficient proposal limit.')
    center = np.asarray(center, dtype=np.float32).reshape(1, -1)
    if domain == 'box' and not ((center >= 0) & (center <= 1)).all():
        raise ValueError('A test center lies outside [0,1]^D.')
    points, lengths = [], []
    used, proposed = 0, 0
    while used < count:
        if proposed >= proposal_limit:
            raise RuntimeError('The proposal budget was exhausted before all valid pairs were collected. '
                               'Increase --proposal-limit or reduce --scale; no partial metric is saved.')
        size = min(max(32, count - used), proposal_limit - proposed)
        noise = rng.normal(0.0, scale, size=(size, center.shape[1])).astype(np.float32)
        candidates = center + noise
        distances = np.linalg.norm(candidates - center, axis=1)
        inside = (((candidates >= 0) & (candidates <= 1)).all(axis=1)
                  if domain == 'box' else np.ones(size, dtype=bool))
        valid_distance = np.isfinite(distances) & (distances > MIN_DISTANCE)
        valid = inside & valid_distance
        take = min(int(valid.sum()), count - used)
        if take:
            points.append(candidates[valid][:take])
            lengths.append(distances[valid][:take])
        proposed += size
        used += take
        if statistics is not None:
            for key, value in {
                'proposed': size, 'outside_domain': int((~inside).sum()),
                'invalid_distance': int((inside & ~valid_distance).sum()),
                'accepted_proposals': int(valid.sum()), 'used': take,
            }.items():
                statistics[key] = statistics.get(key, 0) + value
    return np.concatenate(points), np.concatenate(lengths)


def evaluate_values_and_gradients(model, inputs, need_gradient, device, batch_size):
    """Evaluate the same truncated estimator used in the original holder script."""
    values, gradients = [], []
    for start in range(0, len(inputs), batch_size):
        x = torch.tensor(inputs[start:start + batch_size], dtype=torch.float32, device=device)
        if need_gradient:
            with torch.enable_grad():
                x.requires_grad_(True)
                output = model(x).reshape(-1)
                gradient = torch.autograd.grad(output.sum(), x)[0]
            gradients.append(gradient.detach().cpu().numpy())
        else:
            with torch.no_grad():
                output = model(x).reshape(-1)
        values.append(output.detach().cpu().numpy())
    return np.concatenate(values), np.concatenate(gradients) if need_gradient else None


def estimate_holder_metrics(model, x_test, seed, betas=BETAS, num_base_points=1000,
                            count=1000, scale=0.01, domain='box', device='cpu',
                            eval_batch_size=65536, grad_batch_size=2048, proposal_limit=1000000):
    betas = sorted(set(float(beta) for beta in betas))
    if not betas or any(not 0 < beta <= 2 for beta in betas):
        raise ValueError('Supported beta values lie in (0,2].')
    if num_base_points < 1 or min(eval_batch_size, grad_batch_size) < 1:
        raise ValueError('Point counts and evaluation batch sizes must be positive.')
    rng = np.random.default_rng(int(seed) + 777777)
    indices = rng.choice(len(x_test), size=min(num_base_points, len(x_test)), replace=False)
    centers = x_test[indices].astype(np.float32)
    model = model.to(device).eval().requires_grad_(False)
    need_gradient = any(beta > 1 for beta in betas)
    batch_size = grad_batch_size if need_gradient else eval_batch_size
    pointwise = {beta: [] for beta in betas}
    statistics = {}
    for index, center in enumerate(centers):
        points, distances = sample_perturbations(
            center, rng, count, scale, domain, proposal_limit, statistics
        )
        base_value, base_gradient = evaluate_values_and_gradients(
            model, center[None, :], need_gradient, device, batch_size
        )
        values, gradients = evaluate_values_and_gradients(model, points, need_gradient, device, batch_size)
        differences = np.abs(values - base_value)
        if need_gradient:
            gradient_differences = np.abs(gradients - base_gradient).max(axis=1)
        for beta in betas:
            numerator = differences if beta <= 1 else gradient_differences
            exponent = beta if beta <= 1 else beta - 1
            pointwise[beta].append(float(np.max(numerator / distances**exponent)))
        if (index + 1) % 100 == 0:
            print(f'Processed {index + 1}/{len(centers)} test centers')
    return {beta: max(values) for beta, values in pointwise.items()}, pointwise, indices, statistics


def run_experiment(n, s, output_dir=BASE_DIR, betas=BETAS, num_base_points=1000,
                   count=1000, scale=0.01, domain='box', device=None,
                   eval_batch_size=65536, grad_batch_size=2048, proposal_limit=1000000):
    path = checkpoint_path(output_dir, n, s)
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_saved_model(path, device)
    if checkpoint['n'] != n or checkpoint['s'] != s:
        raise ValueError('Checkpoint identifiers do not match the requested experiment.')
    set_global_seed(checkpoint['run_seed'])
    x_test, _, _ = regenerate_test_data(checkpoint)
    metrics, pointwise, indices, statistics = estimate_holder_metrics(
        model, x_test, checkpoint['run_seed'], betas, num_base_points, count, scale,
        domain, device, eval_batch_size, grad_batch_size, proposal_limit
    )
    shared = {
        'n': n, 's': s, 'run_seed': checkpoint['run_seed'],
        'checkpoint_file': path.name, 'model_state_sha256': checkpoint['model_state_sha256'],
        'model_source': checkpoint['model_source'], 'selected_epoch': checkpoint['selected_epoch'],
        'test_input_sha256': checkpoint['data_hashes']['test']['x'],
        'selected_test_indices': indices.tolist(), 'sampling_seed': checkpoint['run_seed'] + 777777,
        'perturbations_per_center': count, 'coordinate_gaussian_standard_deviation': scale,
        'input_domain': '[0,1]^D' if domain == 'box' else 'R^D',
        'domain_scope': 'ambient input coordinates; not restricted to the embedded sphere',
        'sampling_method': ('whole-vector Gaussian rejection on [0,1]^D; no input projection'
                            if domain == 'box' else 'unrestricted Gaussian draws; only degenerate distances redrawn'),
        'sampling_counts': statistics, 'minimum_distance': MIN_DISTANCE,
        'proposal_limit_per_center': proposal_limit, 'evaluation_dtype': 'float32',
        'eval_batch_size': eval_batch_size, 'grad_batch_size': grad_batch_size,
        'estimator': 'truncated AdaptiveDNN', 'clip_bound': checkpoint['config']['clip_bound'],
        'input_distance_norm': 'Euclidean', 'gradient_difference_norm': 'infinity',
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
        'shared_code_sha256': file_sha256(Path(__file__).with_name('train_best.py')),
    }
    for beta, value in metrics.items():
        output = Path(output_dir) / 'Holder' / f'beta{beta}' / f'n{n}s{s}.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([[n, beta, value]], columns=['n', 'beta', 'Holder_constant']).to_csv(output, index=False)
        record = {**shared, 'beta': beta, 'empirical_metric': value, 'pointwise_maxima': pointwise[beta],
                  'metric_type': 'function quotient' if beta <= 1 else 'autograd-gradient diagnostic'}
        output.with_suffix('.json').write_text(json.dumps(record, sort_keys=True, indent=2), encoding='utf-8')
        print(f'n={n}, s={s}, beta={beta}: empirical metric={value:.8g}')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, nargs='+', default=list(Config().n_list))
    parser.add_argument('--s', type=int, nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=50, help='Original holder default: repetitions 1..50.')
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--betas', type=float, nargs='+', default=list(BETAS))
    parser.add_argument('--num-base-points', type=int, default=1000)
    parser.add_argument('--trials', type=int, default=1000)
    parser.add_argument('--scale', type=float, default=0.01)
    parser.add_argument('--domain', choices=['box', 'unrestricted'], default='box')
    parser.add_argument('--device', default=None)
    parser.add_argument('--eval-batch-size', type=int, default=65536)
    parser.add_argument('--grad-batch-size', type=int, default=2048)
    parser.add_argument('--proposal-limit', type=int, default=1000000)
    args = parser.parse_args()
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    for n in args.n:
        for s in repetitions:
            run_experiment(n, s, args.output_dir, args.betas, args.num_base_points,
                           args.trials, args.scale, args.domain, args.device,
                           args.eval_batch_size, args.grad_batch_size, args.proposal_limit)


if __name__ == '__main__':
    main()
