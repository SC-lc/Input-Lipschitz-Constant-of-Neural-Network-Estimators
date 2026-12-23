"""Train the original RDNN and save its FINAL model for every measurement."""
import os
os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import torch
import torch.nn as nn
import pandas as pd
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
import multiprocessing as mp
from typing import Tuple


BASE_DIR = Path(__file__).resolve().parent
SAMPLE_SIZES = [10, 13, 17, 23, 30, 39, 51, 67, 88, 116, 152, 200]


# ==========================================
# Global Reproducibility Configuration
# ==========================================

def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def make_trial_seed(base_seed: int, n: int, s: int) -> int:
    """
    Generate a stable and non-overlapping random seed for each pair
    ``(sample size n, replication index s)``.
    """
    return base_seed + 100003 * n + 1009 * s


# ==========================================
# 1. Neural Network and Utility Functions
# ==========================================
class RDNN(nn.Module):
    def __init__(self, n, N=100, d=2):
        super(RDNN, self).__init__()
        self.L = math.ceil(0.5 * math.log2(n * math.sqrt(N)))
        self.p = math.ceil(10 * math.sqrt(n) * (N ** 0.25))
        numerator = math.ceil(5 * math.sqrt(n) * (N ** 0.25))
        self.dropout_rate = numerator / self.p

        layers = []
        for i in range(self.L + 1):
            in_features = d if i == 0 else self.p
            linear = nn.Linear(in_features, self.p)
            nn.init.normal_(linear.weight, mean=0.0, std=0.05)
            nn.init.zeros_(linear.bias)
            layers.append(linear)
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(self.dropout_rate))

        out_layer = nn.Linear(self.p, 1)
        nn.init.normal_(out_layer.weight, mean=0.0, std=0.05)
        nn.init.zeros_(out_layer.bias)
        layers.append(out_layer)
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


@torch.no_grad()
def get_lipschitz_constant(model):
    """Return the original spectral product for the deterministic eval model."""
    model.eval()
    lip_const = 1.0
    for module in model.modules():
        if isinstance(module, nn.Linear):
            S = torch.linalg.svdvals(module.weight.detach())
            lip_const *= S[0].item()
    return lip_const


def overall_l2_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """
    Compute the overall L2 loss, that is, the mean squared error (MSE).
    """
    return torch.mean((pred - target) ** 2)


# ==========================================
# 2. Data Generator 
# ==========================================
def generate_fda_data(num_samples, mix_ratio, device, seed):
    """
    Generate functional data under the two-dimensional simulation mechanism
    described in Section 5.1.

    Parameters
    ----------
    num_samples : int
        Number of independent sample paths to generate.
    mix_ratio : float
        Mixture weight governing the proportion of Cauchy-contaminated
        measurement errors.
    device : torch.device
        Target device to which the generated tensors are transferred.
    seed : int
        Random seed used for reproducible data generation.

    Returns
    -------
    tuple
        A tuple ``(X_grid, f0_grid, Y)`` consisting of the design grid, the
        true mean surface evaluated on the grid, and the contaminated
        observations.
    """
    N2 = 10
    N = N2 * N2

    gen = torch.Generator(device='cpu')
    gen.manual_seed(seed)

    with torch.no_grad():
        # 1. Generate the grid points ``X_j`` and the true mean function ``f_0``
        j = torch.linspace(0, 1, steps=N2)
        grid_x1, grid_x2 = torch.meshgrid(j, j, indexing='ij')
        X_grid = torch.stack([grid_x1.flatten(), grid_x2.flatten()], dim=1)

        # Expression for ``f_0``
        tan_val = torch.tan(X_grid[:, 0] ** 2)
        cot_x1_sq = torch.where(torch.abs(tan_val) > 1e-7, 1.0 / tan_val, torch.full_like(tan_val, 1e7))
        f0_grid = -8.0 / (1.0 + torch.exp(cot_x1_sq * torch.cos(2 * math.pi * X_grid[:, 1])))

        # 2. Process error ``eta`` (Gaussian process)
        dist_x1 = X_grid[:, 0].unsqueeze(1) - X_grid[:, 0].unsqueeze(0)
        dist_x2 = X_grid[:, 1].unsqueeze(1) - X_grid[:, 1].unsqueeze(0)
        G0 = torch.cos(2 * math.pi * dist_x1) + torch.cos(2 * math.pi * dist_x2) + 1e-5 * torch.eye(N)
        L_mat = torch.linalg.cholesky(G0)
        eta = torch.randn(num_samples, N, generator=gen) @ L_mat.T

        # 3. Measurement error ``e_ij``
        norm_e = torch.randn(num_samples, N, generator=gen)

        # Generate outlying observations via a normal-Cauchy mixture distribution
        u = torch.rand(num_samples, N, generator=gen)
        cauchy_e = 0.5 * torch.tan(math.pi * (u - 0.5))
        obs_mask = (torch.rand(num_samples, N, generator=gen) < mix_ratio).float()
        e = (1 - obs_mask) * norm_e + obs_mask * cauchy_e

        # Construct the observed responses ``Y``
        Y = f0_grid.unsqueeze(0) + eta + e

    return X_grid.to(device), f0_grid.to(device), Y.to(device)


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tensor_sha256(tensor):
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256(f'{tensor.dtype}|{tuple(tensor.shape)}\n'.encode())
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def model_state_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}\n'.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def checkpoint_path(output_dir, n, s):
    return Path(output_dir) / 'checkpoint' / f'n{n}s{s}.pt'


def runtime_info(device):
    device = torch.device(device)
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'torch': str(torch.__version__), 'numpy': str(np.__version__),
        'pandas': str(pd.__version__), 'cuda': torch.version.cuda,
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else platform.processor(),
        'torch_threads': torch.get_num_threads(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'environment_variables': {name: os.environ.get(name) for name in
                                  ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'MKL_THREADING_LAYER',
                                   'CUBLAS_WORKSPACE_CONFIG', 'CUDA_VISIBLE_DEVICES')},
    }


def load_saved_model(path, device='cpu'):
    """Restore the saved final estimator with Dropout disabled, without training."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['experiment'] != 'RDNN' or checkpoint['model_source'] != 'final_epoch':
        raise ValueError('Expected a final RDNN checkpoint from the paired training script.')
    state = checkpoint['model_state_dict']
    if model_state_sha256(state) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    config = checkpoint['model_config']
    model = RDNN(n=config['n'], N=config['N'], d=config['d'])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), checkpoint


def saved_test_grid(checkpoint):
    """Return the recorded 100 distinct coordinates, not repeated trajectories."""
    grid, target = checkpoint['test_grid'], checkpoint['test_true_mean']
    if (tensor_sha256(grid) != checkpoint['data_hashes']['test_grid'] or
            tensor_sha256(target) != checkpoint['data_hashes']['test_true_mean']):
        raise ValueError('Saved test-grid hash mismatch.')
    return grid, target


# ==========================================
# 2. Single-Trial Task
# ==========================================
def run_single_trial(args):
    """
    args : tuple
        Tuple of the form ``(n, s, epochs, batch_size, mix_ratio, n_test,
        base_seed, output_dir)``. output_dir is the experiment root containing
        perf/ and checkpoint/.
    """
    n, s, epochs, batch_size, mix_ratio, n_test, base_seed, output_dir = args

    trial_seed = make_trial_seed(base_seed, n, s)
    set_global_seed(trial_seed)

    # Initialize the computation device within the child process
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Generate the training data
    X_grid, f0_grid, Y_train = generate_fda_data(n, mix_ratio, device, seed=trial_seed)
    X_train = X_grid.repeat(n, 1)
    Y_train = Y_train.view(-1, 1)
    f0_train = f0_grid.repeat(n).view(-1, 1)

    # --- Model training ---
    model = RDNN(n=n, N=100, d=2).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.HuberLoss(delta=1.0)

    dataset = TensorDataset(X_train, Y_train)
    loader_gen = torch.Generator(device='cpu')
    loader_gen.manual_seed(trial_seed + 1)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=0, generator=loader_gen)

    for epoch in range(epochs):
        model.train()
        for bx, by in loader:
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()

    # --- Evaluation ---
    model.to(device).eval()
    with torch.no_grad():
        train_huber_err = criterion(model(X_train), Y_train).item()

        # Constant baseline: the median of the training responses
        const_value = torch.median(Y_train)

        # Training error of the constant baseline
        train_const_pred = torch.full_like(Y_train, const_value)
        train_const_err = criterion(train_const_pred, Y_train).item()
        train_error = train_huber_err / train_const_err if train_const_err > 0 else float("nan")

        X_test_grid, f0_test_grid, _ = generate_fda_data(n_test, mix_ratio, device, seed=trial_seed + 2)
        X_test = X_test_grid.repeat(n_test, 1)
        f0_test = f0_test_grid.repeat(n_test).view(-1, 1)

        test_error = overall_l2_loss(model(X_test), f0_test).item()

        lip_upper = get_lipschitz_constant(model)

    # Save the exact final model used above, including its test-coordinate grid.
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    path = checkpoint_path(output_dir, n, s)
    metadata = {
        'format_version': 1, 'experiment': 'RDNN', 'n': n, 's': s,
        'run_seed': trial_seed, 'model_source': 'final_epoch',
        'selected_epoch': epochs, 'epoch_numbering': '1-based',
        'model_config': {'n': n, 'N': 100, 'd': 2, 'L': model.L,
                         'width': model.p, 'dropout_rate': model.dropout_rate},
        'model_state_sha256': model_state_sha256(state), 'checkpoint_file': path.name,
        'training_config': {'epochs': epochs, 'batch_size': batch_size, 'base_seed': base_seed,
                            'mix_ratio': mix_ratio, 'n_test': n_test,
                            'train_data_seed': trial_seed, 'shuffle_seed': trial_seed + 1,
                            'test_data_seed': trial_seed + 2,
                            'optimizer': 'original torch.optim.Adam defaults',
                            'learning_rate': 0.001, 'weight_decay': 0.0, 'huber_delta': 1.0},
        'input_domain': {'type': 'box', 'lower': 0.0, 'upper': 1.0, 'dimension': 2},
        'test_design': '100 fixed grid coordinates, repeated for each test trajectory',
        'data_hashes': {'train_grid': tensor_sha256(X_grid), 'train_responses': tensor_sha256(Y_train),
                        'train_true_mean': tensor_sha256(f0_grid),
                        'test_grid': tensor_sha256(X_test_grid),
                        'test_true_mean': tensor_sha256(f0_test_grid)},
        'metrics': {'train_error': train_error, 'test_error': test_error, 'lipschitz': lip_upper},
        'training_error_components': {'train_huber_err': train_huber_err, 'train_const_err': train_const_err},
        'train_error_definition': 'final-model Huber loss / Huber loss of the training-response median predictor',
        'test_error_definition': 'original MSE against the noise-free true mean, over repeated test grids',
        'spectral_formula': 'product of Linear-layer spectral norms; ReLU and eval-mode Dropout factors are one',
        'spectral_arithmetic': 'original torch.linalg.svdvals(weight)[0]',
        'inference_mode': 'eval; dropout disabled',
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state, 'test_grid': X_test_grid.detach().cpu().clone(),
                'test_true_mean': f0_test_grid.detach().cpu().clone(), **metadata}, path)
    path.with_suffix('.json').write_text(json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8')

    perf_dir = Path(output_dir) / 'perf'
    perf_dir.mkdir(parents=True, exist_ok=True)
    res = pd.DataFrame([[n, train_error, test_error, lip_upper]],
                       columns=['sample_size', 'train_error', 'test_error', 'lipschitz upper bound'])
    res.to_csv(perf_dir / f'n{n}s{s}.csv', index=False, header=True)

    return f"[Done] n={n}, s={s} | Train_Error: {train_error:.6f}, Test MSE: {test_error:.6f}, Lipschitz Upper Bound: {lip_upper:.6f}"


# ==========================================
# 4. Main-Process Control
# ==========================================
def main():
    if not os.environ.get("OMP_NUM_THREADS", "").isdigit():
        os.environ["OMP_NUM_THREADS"] = "1"

    # Defaults retain the original experimental and multiprocessing settings.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, nargs='+', default=list(SAMPLE_SIZES))
    parser.add_argument('--s', type=int, nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--mix-ratio', type=float, default=0.3)
    parser.add_argument('--n-test', type=int, default=100)
    parser.add_argument('--base-seed', type=int, default=20260402)
    parser.add_argument('--processes', type=int, default=3)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    args = parser.parse_args()
    if args.epochs < 1 or args.processes < 1:
        raise ValueError('epochs and processes must be positive.')
    sample_sizes, output_dir = args.n, args.output_dir
    epochs, batch_size, mix_ratio = args.epochs, args.batch_size, args.mix_ratio
    n_test, base_seed = args.n_test, args.base_seed
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Starting experiments on {device}...")

    tasks = []
    for n in sample_sizes:

        for s in repetitions:
            tasks.append((n, s, epochs, batch_size, mix_ratio, n_test, base_seed, output_dir))

    # Use the 'spawn' start method, which is commonly adopted in CUDA-based multiprocessing
    mp.set_start_method('spawn', force=True)

    # Adjust ``num_processes`` according to the available GPU memory
    num_processes = args.processes
    print(f"Total tasks: {len(tasks)} | Processes: {num_processes}")

    with mp.Pool(processes=num_processes) as pool:
        for i, result in enumerate(pool.imap_unordered(run_single_trial, tasks)):
            if i % 1 == 0:
                print(f"Progress: {i+1}/{len(tasks)} - {result}")

    print("All experiments finished!")


if __name__ == '__main__':
    main()
