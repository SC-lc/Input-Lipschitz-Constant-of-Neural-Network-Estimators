"""Measure the saved validation-best Neural-X predictor."""
import argparse
import json
import math
from pathlib import Path

from train_best import (
    BASE_DIR, MECHANISMS, SAMPLE_SIZES, checkpoint_path, file_sha256,
    load_saved_model, load_test_data, runtime_info, set_global_seed,
)
import pandas as pd
import torch


BETAS = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
MIN_DISTANCE = 1e-12


@torch.no_grad()
def sample_perturbations(center, generator, count=1000, scale=0.01, bounds=(0.0, 1.0),
                         proposal_limit=10000000, statistics=None):
    """Draw exactly count valid whole vectors; bounds=None means unrestricted."""
    if count < 1 or scale <= 0 or not math.isfinite(scale) or proposal_limit < count:
        raise ValueError('Use a positive count/scale and a sufficient proposal limit.')
    center = center.detach().reshape(1, -1)
    if bounds is not None:
        lower, upper = bounds
        if not bool(((center >= lower) & (center <= upper)).all()):
            raise ValueError('A test center is outside the recorded input domain.')
    points, lengths = [], []
    used = proposed = 0
    counts = {'proposed': 0, 'outside_domain': 0, 'degenerate_distance': 0, 'used': 0}
    while used < count:
        if proposed >= proposal_limit:
            raise RuntimeError('Rejection proposal limit reached; adjust scale or proposal-limit.')
        size = min(count - used, proposal_limit - proposed)
        noise = torch.randn(size, center.shape[1], device=center.device, dtype=center.dtype,
                            generator=generator) * scale
        candidates = center + noise
        distances = torch.linalg.vector_norm(candidates - center, ord=2, dim=1)
        inside = (((candidates >= lower) & (candidates <= upper)).all(dim=1)
                  if bounds is not None else torch.ones(size, dtype=torch.bool, device=center.device))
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


def estimate_holder_metrics(model, inputs, sampling_seed, betas=BETAS, n_points=500,
                            count=1000, scale=0.01, bounds=(0.0, 1.0), eval_device='cpu',
                            batch_size=2048, proposal_limit=10000000):
    betas = sorted(set(float(beta) for beta in betas))
    if not betas or any(not 0 < beta <= 2 for beta in betas):
        raise ValueError('Supported beta values lie in (0,2].')
    if n_points < 1 or batch_size < 1 or len(inputs) < 1:
        raise ValueError('Point counts and evaluation batch size must be positive.')
    eval_device = torch.device(eval_device)
    generator = torch.Generator(device=eval_device).manual_seed(int(sampling_seed))
    inputs = inputs.to(eval_device)
    indices = torch.randperm(len(inputs), device=eval_device, generator=generator)[:min(n_points, len(inputs))]
    model = model.to(eval_device).eval().requires_grad_(False)
    need_gradient = any(beta > 1 for beta in betas)
    pointwise, statistics = {beta: [] for beta in betas}, {}
    for index, selected in enumerate(indices):
        center = inputs[selected]
        points, distances = sample_perturbations(center, generator, count, scale, bounds, proposal_limit, statistics)
        base_value, base_gradient = evaluate_values_and_gradients(model, center.reshape(1, -1), need_gradient, batch_size)
        values, gradients = evaluate_values_and_gradients(model, points, need_gradient, batch_size)
        differences = torch.abs(values - base_value)
        if need_gradient:
            gradient_differences = torch.abs(gradients - base_gradient).amax(dim=1)
        for beta in betas:
            numerator = differences if beta <= 1 else gradient_differences
            exponent = beta if beta <= 1 else beta - 1
            pointwise[beta].append(float((numerator / distances.pow(exponent)).max().item()))
        if (index + 1) % 100 == 0:
            print(f'Processed {index + 1}/{len(indices)} test centers')
    return {beta: max(values) for beta, values in pointwise.items()}, pointwise, indices.cpu(), statistics


def run_experiment(m_type, n, s, output_dir=BASE_DIR, betas=BETAS, n_points=500, count=1000,
                   scale=0.01, domain='recorded', eval_device=None, batch_size=2048, proposal_limit=10000000):
    path = checkpoint_path(output_dir, m_type, n, s)
    eval_device = eval_device or ('cuda' if torch.cuda.is_available() else 'cpu')
    model, checkpoint = load_saved_model(path, eval_device)
    if (checkpoint['mechanism'], checkpoint['n'], checkpoint['s']) != (m_type, n, s):
        raise ValueError('Checkpoint identifiers do not match the requested experiment.')
    set_global_seed(checkpoint['repeat_seed'])
    inputs, _ = load_test_data(path, checkpoint)
    config = checkpoint['input_domain']
    if domain not in ('recorded', 'unrestricted'):
        raise ValueError('domain must be recorded or unrestricted.')
    bounds = (config['lower'], config['upper']) if domain == 'recorded' and config['type'] == 'box' else None
    sampling_seed = checkpoint['holder_seed']
    metrics, pointwise, indices, statistics = estimate_holder_metrics(
        model, inputs, sampling_seed, betas, n_points, count, scale, bounds, eval_device, batch_size, proposal_limit
    )
    shared = {
        'mechanism': m_type, 'n': n, 's': s, 'checkpoint_file': path.name,
        'model_state_sha256': checkpoint['model_state_sha256'], 'model_source': checkpoint['model_source'],
        'selected_epoch': checkpoint['selected_epoch'], 'best_validation_mse': checkpoint['best_validation_mse'],
        'model_config': checkpoint['model_config'], 'prediction_function': checkpoint['prediction_function'],
        'beta_n': checkpoint['beta_n'], 'test_data_file': checkpoint['test_data_file'],
        'test_data_hashes': checkpoint['test_data_hashes'], 'selected_test_indices': indices.tolist(),
        'sampling_seed': sampling_seed, 'perturbations_per_center': count,
        'coordinate_gaussian_standard_deviation': scale, 'domain_bounds': list(bounds) if bounds else None,
        'sampling_method': 'whole-vector Gaussian rejection' if bounds else 'unrestricted Gaussian vectors',
        'sampling_counts': statistics, 'minimum_distance': MIN_DISTANCE,
        'input_distance_norm': 'Euclidean', 'gradient_difference_norm': 'infinity',
        'evaluation_dtype': 'float32', 'evaluation_batch_size': batch_size, 'proposal_limit_per_center': proposal_limit,
        'environment': runtime_info(eval_device), 'script_sha256': file_sha256(__file__),
        'shared_code_sha256': file_sha256(Path(__file__).with_name('train_best.py')),
    }
    for beta, value in metrics.items():
        folder = Path(output_dir) / 'Holder' / m_type / f'beta{beta}'
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([[n, beta, value]], columns=['sample_size', 'beta', 'holder_constant']).to_csv(
            folder / f'n{n}s{s}.csv', index=False
        )
        record = {**shared, 'beta': beta, 'empirical_metric': value, 'pointwise_maxima': pointwise[beta],
                  'metric_type': 'function quotient' if beta <= 1 else 'autograd-gradient diagnostic'}
        (folder / f'n{n}s{s}.json').write_text(json.dumps(record, sort_keys=True, indent=2), encoding='utf-8')
        print(f'{m_type} n={n} s={s} beta={beta}: empirical metric={value:.8g}')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mechanisms', nargs='+', choices=MECHANISMS, default=list(MECHANISMS))
    parser.add_argument('--n', nargs='+', type=int, default=list(SAMPLE_SIZES))
    parser.add_argument('--s', nargs='+', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=50, help='Match the training script')
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--betas', nargs='+', type=float, default=list(BETAS))
    parser.add_argument('--n-points', type=int, default=500)
    parser.add_argument('--trials', type=int, default=1000)
    parser.add_argument('--scale', type=float, default=0.01)
    parser.add_argument('--domain', choices=['recorded', 'unrestricted'], default='recorded')
    parser.add_argument('--device', default=None)
    parser.add_argument('--batch-size', type=int, default=2048)
    parser.add_argument('--proposal-limit', type=int, default=10000000)
    args = parser.parse_args()
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    for m_type in args.mechanisms:
        for n in args.n:
            for s in repetitions:
                run_experiment(m_type, n, s, args.output_dir, args.betas, args.n_points, args.trials,
                               args.scale, args.domain, args.device, args.batch_size, args.proposal_limit)


if __name__ == '__main__':
    main()
