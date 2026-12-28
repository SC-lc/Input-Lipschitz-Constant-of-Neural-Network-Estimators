"""Measure batch-conditional empirical smoothness of the saved best DFR network."""
import argparse
import json
import math
from pathlib import Path

import dfr_train as training
from dfr_train import (
    BASE_DIR, SAMPLE_SIZES, CONTINUOUS_INDICES, BINARY_INDICES, BOUNDED_INDICES,
    LOWER_BOUNDS, UPPER_BOUNDS, checkpoint_path, file_sha256, load_saved_model,
    load_test_inputs, runtime_info, set_global_seed, resolve_device,
)
import numpy as np
import pandas as pd
import torch


BETAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
MIN_DISTANCE = 1e-8


@torch.no_grad()
def sample_perturbations(center, generator, count=1000, scale=0.01,
                         proposal_limit=1000000, statistics=None):
    """Draw exactly count accepted continuous probes; keep binary inputs fixed."""
    if count < 1 or scale <= 0 or not math.isfinite(scale) or proposal_limit < count:
        raise ValueError('Use a positive count/scale and a sufficient proposal limit.')
    center = torch.as_tensor(center, dtype=torch.float32, device='cpu').detach().reshape(1, -1)
    lower = torch.tensor(LOWER_BOUNDS, dtype=center.dtype)
    upper = torch.tensor(UPPER_BOUNDS, dtype=center.dtype)
    if not bool(((center[:, BOUNDED_INDICES] >= lower) & (center[:, BOUNDED_INDICES] <= upper)).all()):
        raise ValueError('A test center is outside its bounded-coordinate support.')
    if not bool(((center[:, BINARY_INDICES] == 0) | (center[:, BINARY_INDICES] == 1)).all()):
        raise ValueError('The last three coordinates must be binary.')
    used = proposed = 0
    points, lengths = [], []
    counts = {'proposed': 0, 'outside_domain': 0, 'degenerate_distance': 0, 'used': 0}
    while used < count:
        if proposed >= proposal_limit:
            raise RuntimeError('Rejection proposal limit reached; adjust --scale or --proposal-limit.')
        size = min(count - used, proposal_limit - proposed)
        noise = torch.randn(size, len(CONTINUOUS_INDICES), dtype=center.dtype,
                            generator=generator, device='cpu') * scale
        candidates = center.repeat(size, 1)
        candidates[:, CONTINUOUS_INDICES] += noise
        distances = torch.linalg.vector_norm(candidates - center, ord=2, dim=1)
        inside = ((candidates[:, BOUNDED_INDICES] >= lower) &
                  (candidates[:, BOUNDED_INDICES] <= upper)).all(dim=1)
        nondegenerate = torch.isfinite(distances) & (distances > MIN_DISTANCE)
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
    return torch.cat(points), torch.cat(lengths)


def evaluate_conditional_values_and_jacobians(model, context, index, points,
                                              need_jacobian, batch_size=64):
    """Evaluate independent contexts and differentiate only the replaced row.

    Inputs to the original model have shape (probe_count, context_size, p).
    Norm.axis=-2 therefore acts along context_size, never along probe_count.
    Other rows are fixed inputs but their hidden activations remain part of
    the computation graph. This includes all indirect normalization effects.
    """
    points = points.to(context.device, dtype=context.dtype)
    values, jacobians = [], []
    for start in range(0, len(points), batch_size):
        with torch.set_grad_enabled(need_jacobian):
            x = points[start:start + batch_size].detach().requires_grad_(need_jacobian)
            size = len(x)
            batches = torch.cat((context[:index].unsqueeze(0).expand(size, -1, -1),
                                 x.unsqueeze(1),
                                 context[index + 1:].unsqueeze(0).expand(size, -1, -1)), dim=1)
            output = model(batches)[:, index, :]
            if need_jacobian:
                rows = []
                for output_index in range(output.shape[1]):
                    gradient = torch.autograd.grad(
                        output[:, output_index].sum(), x,
                        retain_graph=output_index + 1 < output.shape[1], create_graph=False
                    )[0]
                    rows.append(gradient[:, CONTINUOUS_INDICES].detach())
                jacobians.append(torch.stack(rows, dim=1))
        values.append(output.detach())
    return torch.cat(values), torch.cat(jacobians) if need_jacobian else None


def estimate_holder_metrics(model, inputs, sampling_seed, betas=BETAS, n_points=None,
                            count=1000, scale=0.01, eval_device='auto', batch_size=64,
                            proposal_limit=1000000):
    betas = sorted(set(float(beta) for beta in betas))
    if not betas or any(not 0 < beta <= 2 for beta in betas):
        raise ValueError('Supported beta values lie in (0,2].')
    inputs = torch.as_tensor(inputs, dtype=torch.float32, device='cpu').detach()
    if inputs.ndim != 2 or inputs.shape[1] != 9 or len(inputs) < 1 or batch_size < 1:
        raise ValueError('Use a nonempty nine-coordinate test batch and a positive batch size.')
    if n_points is not None and not 1 <= n_points <= len(inputs):
        raise ValueError('--n-points must be between 1 and the saved test-set size.')
    if count < 1 or scale <= 0 or not math.isfinite(scale) or proposal_limit < count:
        raise ValueError('Use a positive count/scale and a sufficient proposal limit.')
    eval_device = resolve_device(eval_device)
    model = model.to(device=eval_device, dtype=torch.float32).eval().requires_grad_(False)
    context = inputs.to(eval_device)
    generator = torch.Generator(device='cpu').manual_seed(int(sampling_seed))
    rng = np.random.default_rng(int(sampling_seed))
    size = len(inputs) if n_points is None else n_points
    indices = rng.choice(len(inputs), size, replace=False)
    maxima = torch.empty((size, len(betas)), dtype=torch.float32, device=eval_device)
    statistics = {}
    need_jacobian = any(beta > 1 for beta in betas)
    for number, index in enumerate(indices):
        index = int(index)
        center = inputs[index]
        points, distances = sample_perturbations(center, generator, count, scale, proposal_limit, statistics)
        all_points = torch.cat((center.reshape(1, -1), points), dim=0)
        values, jacobians = evaluate_conditional_values_and_jacobians(
            model, context, index, all_points, need_jacobian, batch_size
        )
        distances = distances.to(eval_device)
        value_differences = (values[1:] - values[:1]).abs().amax(dim=1)
        if need_jacobian:
            derivative_differences = (jacobians[1:] - jacobians[:1]).abs().amax(dim=(1, 2))
        # Retain all reductions on the evaluation device until every center is done.
        center_maxima = []
        for beta in betas:
            numerator = value_differences if beta <= 1 else derivative_differences
            exponent = beta if beta <= 1 else beta - 1
            center_maxima.append((numerator / distances.pow(exponent)).max())
        maxima[number] = torch.stack(center_maxima)
        if (number + 1) % 20 == 0 or number + 1 == len(indices):
            print(f'Processed {number + 1}/{len(indices)} centers; fixed context size={len(inputs)}', flush=True)
    table = maxima.cpu().numpy()
    if not np.isfinite(table).all():
        raise ValueError('Non-finite empirical metric; inspect the checkpoint and perturbation scale.')
    pointwise = {beta: table[:, index].tolist() for index, beta in enumerate(betas)}
    metrics = {beta: float(table[:, index].max()) for index, beta in enumerate(betas)}
    return metrics, pointwise, indices.tolist(), statistics


def run_experiment(n, s, output_dir=BASE_DIR, betas=BETAS, n_points=None, count=1000,
                   scale=0.01, eval_device='auto', batch_size=64, proposal_limit=1000000):
    eval_device = resolve_device(eval_device)
    path = checkpoint_path(output_dir, n, s)
    model, checkpoint = load_saved_model(path, eval_device)
    if (checkpoint['n'], checkpoint['s']) != (n, s):
        raise ValueError('Checkpoint identifiers do not match the requested experiment.')
    set_global_seed(checkpoint['run_seed'])
    inputs = load_test_inputs(checkpoint)
    print(f'n={n} s={s}: device={eval_device}; fixed context size={len(inputs)}; '
          f'probes per center={count}; model={training.MODEL_IMPLEMENTATION}', flush=True)
    metrics, pointwise, indices, statistics = estimate_holder_metrics(
        model, inputs, checkpoint['holder_seed'], betas, n_points, count, scale,
        eval_device, batch_size, proposal_limit
    )
    shared = {
        'n': n, 's': s, 'checkpoint_file': path.name, 'model_source': checkpoint['model_source'],
        'model_state_sha256': checkpoint['model_state_sha256'], 'selected_epoch': checkpoint['selected_epoch'],
        'best_validation_loss': checkpoint['best_validation_loss'], 'model_config': checkpoint['model_config'],
        'training_model_definition': checkpoint.get('model_definition', {'implementation': 'not recorded'}),
        'evaluation_model_definition': training.model_definition_record(),
        'measurement_target': checkpoint['holder_prediction_function'],
        'context': 'entire saved test batch; only the current center row is replaced',
        'context_size': len(inputs), 'context_sha256': checkpoint['saved_tensor_hashes']['test_inputs'],
        'selected_test_indices': indices, 'sampling_seed': checkpoint['holder_seed'],
        'perturbations_per_center': count, 'coordinate_gaussian_standard_deviation': scale,
        'input_domain': checkpoint['input_domain'], 'perturbed_indices': list(CONTINUOUS_INDICES),
        'fixed_indices': list(BINARY_INDICES), 'derivative_indices': list(CONTINUOUS_INDICES),
        'scope': 'batch-conditional continuous-coordinate diagnostics within fixed binary strata',
        'sampling_method': 'whole-vector rejection for bounded coordinates; binary inputs fixed; CPU generator',
        'sampling_counts': statistics, 'minimum_distance': MIN_DISTANCE,
        'input_distance_norm': 'Euclidean', 'output_difference_norm': 'infinity, as in the supplied Holder code',
        'derivative_difference_norm': 'maximum absolute entry over output components and continuous input coordinates',
        'spectral_upper_bound': checkpoint['metrics']['lipschitz'],
        'evaluation_dtype': 'float32', 'evaluation_batch_size': batch_size,
        'batch_size_meaning': 'independent full-context replicas, not normalization context rows',
        'proposal_limit_per_center': proposal_limit, 'environment': runtime_info(eval_device),
        'script_sha256': file_sha256(__file__), 'shared_code_sha256': file_sha256(training.__file__),
    }
    for beta, value in metrics.items():
        folder = Path(output_dir) / 'Holder' / f'beta{beta}'
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([[n, beta, value]], columns=['sample_size', 'beta', 'holder_constant']).to_csv(
            folder / f'n{n}s{s}.csv', index=False
        )
        record = {**shared, 'beta': beta, 'empirical_metric': value, 'pointwise_maxima': pointwise[beta],
                  'distance_exponent': beta if beta <= 1 else beta - 1,
                  'metric_type': 'batch-conditional function quotient' if beta <= 1
                                 else 'batch-conditional autograd-gradient diagnostic'}
        (folder / f'n{n}s{s}.json').write_text(json.dumps(record, sort_keys=True, indent=2), encoding='utf-8')
        print(f'n={n} s={s} beta={beta}: batch-conditional empirical metric={value:.8g}')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', nargs='+', type=int, default=list(SAMPLE_SIZES))
    parser.add_argument('--s', nargs='+', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--betas', nargs='+', type=float, default=list(BETAS))
    parser.add_argument('--n-points', type=int, default=None,
                        help='Number of test centers; default: all. The full context is always retained.')
    parser.add_argument('--trials', type=int, default=1000)
    parser.add_argument('--scale', type=float, default=0.01)
    parser.add_argument('--device', default='auto', help='auto prefers CUDA; use cuda, cuda:1, or cpu explicitly.')
    parser.add_argument('--batch-size', type=int, default=64,
                        help='Independent full-context replicas per forward pass, default: 64.')
    parser.add_argument('--proposal-limit', type=int, default=1000000)
    args = parser.parse_args()
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    for n in args.n:
        for s in repetitions:
            run_experiment(n, s, args.output_dir, args.betas, args.n_points, args.trials,
                           args.scale, args.device, args.batch_size, args.proposal_limit)


if __name__ == '__main__':
    main()
