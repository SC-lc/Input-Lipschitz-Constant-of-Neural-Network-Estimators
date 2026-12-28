"""Measure empirical input smoothness of the saved best FAST-NN."""
import os

# Set this before importing PyTorch or creating a CUDA context.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import fast_train as training
from fast_train import (
    BASE_DIR, checkpoint_path, set_seed, derive_seed, file_sha256,
    load_best_model, regenerate_test_data, resolve_device, runtime_info,
)


BETAS = (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
MIN_DISTANCE = 1e-10
DEFAULT_CENTERS = 500
DEFAULT_BATCH_SIZE = 2048
DEFAULT_CENTER_BATCH_SIZE = 8


def evaluation_device(value='cuda'):
    """Use CUDA by default; never silently replace a requested GPU with CPU."""
    device = resolve_device(value)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu.')
    return device


def configure_reproducibility():
    """Use deterministic evaluation kernels without changing the saved model."""
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def sample_gaussian_perturbations(center, count, scale, generator):
    """Retain the original CPU float64 draw order and unrestricted probe law."""
    if count < 1 or scale <= 0 or not np.isfinite(scale):
        raise ValueError('The perturbation count and scale must be positive and finite.')
    center = torch.as_tensor(center, dtype=torch.float64, device='cpu').reshape(1, -1)
    candidates = center + scale * torch.randn(
        count, center.shape[1], dtype=torch.float64, generator=generator, device='cpu'
    )
    distances = torch.linalg.vector_norm(candidates - center, dim=1)
    # This denominator check is not an input-domain constraint.
    if not torch.isfinite(distances).all() or torch.any(distances <= MIN_DISTANCE):
        raise ValueError('A probe distance is non-finite or too small for a stable quotient; '
                         'check the inputs or increase --scale. No probes were replaced.')
    return candidates, distances


def evaluate_batch(model, inputs, need_gradient):
    """Return values and input gradients on the current evaluation device."""
    x = inputs.detach()
    if need_gradient:
        with torch.enable_grad():
            x.requires_grad_(True)
            output = model(x, is_training=False).reshape(-1)
            # FAST-NN has no batch-dependent layers, so each row has its own gradient.
            gradient = torch.autograd.grad(output.sum(), x)[0]
        return output.detach(), gradient.detach()
    with torch.no_grad():
        output = model(x, is_training=False).reshape(-1)
    return output.detach(), None


def values_and_gradients(model, inputs, need_gradient, device, batch_size):
    """Evaluate the centers in batches and keep their results on the device."""
    values, gradients = [], []
    for start in range(0, len(inputs), batch_size):
        x = inputs[start:start + batch_size].to(device)
        output, gradient = evaluate_batch(model, x, need_gradient)
        values.append(output)
        if need_gradient:
            gradients.append(gradient)
    return torch.cat(values), torch.cat(gradients) if need_gradient else None


def estimate_empirical_metrics(model, centers, betas=BETAS, count=1000, scale=0.01,
                               perturbation_seed=42, device='cuda',
                               batch_size=DEFAULT_BATCH_SIZE,
                               center_batch_size=DEFAULT_CENTER_BATCH_SIZE):
    """Batch probes across centers and compute all beta metrics on the device.

    For 0 < beta <= 1, use |f(z)-f(x)| / ||z-x||_2**beta.
    For 1 < beta <= 2, use ||grad f(z)-grad f(x)||_inf / ||z-x||_2**(beta-1).
    Both metrics take the maximum over all sampled pairs. The latter is an
    empirical gradient diagnostic, not a classical C^beta certificate for ReLU.
    """
    betas = sorted(set(float(beta) for beta in betas))
    if not betas or any(not 0 < beta <= 2 for beta in betas):
        raise ValueError('Supported beta values lie in (0, 2].')
    if batch_size < 1 or center_batch_size < 1:
        raise ValueError('Both batch sizes must be positive.')
    if count < 1 or scale <= 0 or not np.isfinite(scale):
        raise ValueError('The perturbation count and scale must be positive and finite.')
    centers = torch.as_tensor(centers, dtype=torch.float64, device='cpu')
    if centers.ndim != 2 or len(centers) == 0:
        raise ValueError('centers must be a nonempty two-dimensional array.')

    device = evaluation_device(device)
    configure_reproducibility()
    use_cuda = device.type == 'cuda'
    model = model.to(device=device, dtype=torch.float64).eval().requires_grad_(False)
    generator = torch.Generator(device='cpu').manual_seed(int(perturbation_seed))
    need_gradient = any(beta > 1 for beta in betas)

    # Evaluate each center exactly once, in batches rather than one point at a time.
    base_values, base_gradients = values_and_gradients(
        model, centers, need_gradient, device, batch_size
    )
    beta_tensor = torch.tensor(betas, dtype=torch.float64, device=device).reshape(1, -1)
    value_mask = beta_tensor <= 1
    exponents = torch.where(value_mask, beta_tensor, beta_tensor - 1)
    maxima = torch.empty((len(centers), len(betas)), dtype=torch.float64, device=device)

    for center_start in range(0, len(centers), center_batch_size):
        center_stop = min(center_start + center_batch_size, len(centers))
        group_size = center_stop - center_start
        total_probes = group_size * count

        # Keep CPU random draws shaped (count, p), once per center, as in the original.
        # Staging only a few centers avoids allocating the full 500,000-point array.
        probes = torch.empty((total_probes, centers.shape[1]), dtype=torch.float64,
                             device='cpu', pin_memory=use_cuda)
        distances = torch.empty(total_probes, dtype=torch.float64,
                                device='cpu', pin_memory=use_cuda)
        for local_index, center_index in enumerate(range(center_start, center_stop)):
            candidates, lengths = sample_gaussian_perturbations(
                centers[center_index], count, scale, generator
            )
            begin = local_index * count
            probes[begin:begin + count].copy_(candidates)
            distances[begin:begin + count].copy_(lengths)

        device_distances = distances.to(device, non_blocking=use_cuda)
        quotients = torch.empty((total_probes, len(betas)), dtype=torch.float64, device=device)
        for begin in range(0, total_probes, batch_size):
            end = min(begin + batch_size, total_probes)
            x = probes[begin:end].to(device, non_blocking=use_cuda)
            values, gradients = evaluate_batch(model, x, need_gradient)
            # A model batch can cross a center boundary; map every probe to its center.
            center_indices = torch.arange(begin, end, device=device) // count + center_start
            value_difference = (values - base_values[center_indices]).abs()
            if need_gradient:
                gradient_difference = (gradients - base_gradients[center_indices]).abs().amax(dim=1)
                numerators = torch.where(value_mask, value_difference[:, None],
                                         gradient_difference[:, None])
            else:
                numerators = value_difference[:, None]
            quotients[begin:end] = numerators / device_distances[begin:end, None].pow(exponents)

        maxima[center_start:center_stop] = quotients.reshape(group_size, count, len(betas)).amax(dim=1)
        if center_stop // 50 > center_start // 50 or center_stop == len(centers):
            print(f'Processed {center_stop}/{len(centers)} test centers', flush=True)

    # Transfer only the final center-by-beta table, never the large input gradients.
    maxima_cpu = maxima.cpu().numpy()
    if not np.isfinite(maxima_cpu).all():
        raise ValueError('Non-finite empirical metrics; check the checkpoint and input scale.')
    pointwise = {beta: maxima_cpu[:, index].tolist() for index, beta in enumerate(betas)}
    metrics = {beta: float(maxima_cpu[:, index].max()) for index, beta in enumerate(betas)}
    statistics = {'generated': len(centers) * count, 'used': len(centers) * count}
    return metrics, pointwise, statistics


def run_experiment(n, seed, output_dir=BASE_DIR, betas=BETAS, n_centers=DEFAULT_CENTERS,
                   count=1000, scale=0.01, device='cuda', batch_size=DEFAULT_BATCH_SIZE,
                   center_batch_size=DEFAULT_CENTER_BATCH_SIZE):
    device = evaluation_device(device)
    set_seed(seed)
    path = checkpoint_path(output_dir, n, seed)
    model, checkpoint = load_best_model(path)
    config = checkpoint['config']
    if checkpoint['method'] != 'fast-nn' or config['n'] != n or config['seed'] != seed:
        raise ValueError('Checkpoint identifiers do not match the requested FAST-NN run.')
    data = regenerate_test_data(checkpoint)
    if not 1 <= n_centers <= len(data['observed']):
        raise ValueError(f'Requested {n_centers} distinct centers, but the test set contains '
                         f'{len(data["observed"])} points. Set --centers to a valid count.')
    point_seed, perturbation_seed = derive_seed(seed, 400), derive_seed(seed, 401)
    selected = np.random.default_rng(point_seed).choice(
        len(data['observed']), n_centers, replace=False
    )
    # Hash the actual imported module before the expensive calculation starts.
    source_hashes = {'script_sha256': file_sha256(__file__),
                     'shared_code_sha256': file_sha256(training.__file__)}
    print(f'Device={device}; centers={n_centers}; probes per center={count}; '
          f'model batch size={batch_size}; center group size={center_batch_size}; dtype=float64',
          flush=True)
    metrics, pointwise, statistics = estimate_empirical_metrics(
        model, data['observed'][selected], betas, count, scale, perturbation_seed,
        device, batch_size, center_batch_size
    )
    environment = runtime_info(device)
    environment['cublas_workspace_config'] = os.environ.get('CUBLAS_WORKSPACE_CONFIG')
    environment['cuda_device_name'] = torch.cuda.get_device_name(device) if device.type == 'cuda' else None
    shared = {
        'n': int(n), 'seed': int(seed), 'method': 'fast-nn', 'config': config,
        'model_source': checkpoint['model_source'], 'checkpoint_file': path.name,
        'model_state_sha256': checkpoint['model_state_sha256'], 'best_epoch': checkpoint['best_epoch'],
        'epoch_numbering': '1-based', 'input_coordinates': 'raw p-dimensional observations',
        'evaluation_domain': 'R^p; unrestricted raw-input Gaussian probes',
        'data_recipe': checkpoint['data_recipe'],
        'test_input_sha256': checkpoint['data_hashes']['test']['observed'],
        'number_of_test_centers': int(n_centers),
        'selected_test_indices': selected.tolist(), 'point_seed': point_seed,
        'perturbation_seed': perturbation_seed, 'perturbations_per_center': int(count),
        'coordinate_gaussian_standard_deviation': float(scale), 'minimum_distance': MIN_DISTANCE,
        'sampling_counts': statistics,
        'sampling_method': 'independent Gaussian vectors; no domain constraint or resampling',
        'sampling_rng': 'CPU torch.Generator; original per-center draw shapes and order',
        'evaluation_dtype': 'float64', 'evaluation_batch_size': int(batch_size),
        'center_batch_size': int(center_batch_size),
        'gradient_difference_norm': 'infinity', 'input_distance_norm': 'Euclidean',
        'relu_derivative_at_zero': 0.0,
        'reproducibility_scope': 'same checkpoint, software, device, seeds, and batch settings; '
                                 'cross-device or cross-batch floating-point equality is not guaranteed',
        'environment': environment, **source_hashes,
    }
    for beta, value in metrics.items():
        output = Path(output_dir) / 'Holder' / f'beta{beta}' / f'n{n}s{seed}.csv'
        output.parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(output, [[n, beta, value, checkpoint['best_epoch']]], delimiter=',',
                   fmt=['%d', '%.8g', '%.18e', '%d'])
        metadata = {
            **shared, 'beta': beta, 'empirical_metric': value, 'pointwise_maxima': pointwise[beta],
            'distance_exponent': beta if beta <= 1 else beta - 1,
            'metric_type': ('sampled_function_difference_quotient' if beta <= 1
                            else 'sampled_autograd_gradient_quotient; no classical C^beta certificate'),
        }
        output.with_suffix('.json').write_text(
            json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8'
        )
        print(f'beta={beta}: empirical metric={value:.10g}; saved: {output}')
    print(f'Loaded best epoch {checkpoint["best_epoch"]}; '
          f'model hash {checkpoint["model_state_sha256"][:16]}')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=2)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--betas', type=float, nargs='+', default=list(BETAS))
    parser.add_argument('--centers', type=int, default=DEFAULT_CENTERS,
                        help='Number of distinct test centers (default: 500).')
    parser.add_argument('--trials', type=int, default=1000,
                        help='Gaussian perturbations per test center (default: 1000).')
    parser.add_argument('--scale', type=float, default=0.01,
                        help='Gaussian standard deviation per coordinate.')
    parser.add_argument('--batch-size', type=int, default=DEFAULT_BATCH_SIZE,
                        help='Maximum points per forward/backward pass (default: 2048).')
    parser.add_argument('--center-batch-size', type=int, default=DEFAULT_CENTER_BATCH_SIZE,
                        help='Centers whose probes are staged together (default: 8).')
    parser.add_argument('--device', default='cuda',
                        help='Evaluation device: cuda (default), cuda:1, cpu, or auto.')
    args = parser.parse_args()
    run_experiment(n=args.n, seed=args.seed, output_dir=args.output_dir, betas=args.betas,
                   n_centers=args.centers, count=args.trials, scale=args.scale,
                   device=args.device, batch_size=args.batch_size,
                   center_batch_size=args.center_batch_size)


if __name__ == '__main__':
    main()
