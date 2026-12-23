"""Train Neural-X and save the model with the lowest observed validation MSE."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import hashlib
import json
from pathlib import Path
import platform
import math
import random
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import copy
from dataclasses import dataclass, asdict


BASE_DIR = Path(__file__).resolve().parent
MECHANISMS = ('m1', 'm2', 'm3')
SAMPLE_SIZES = [100, 167, 279, 465, 776, 1294, 2159, 3603, 6012, 10000]


def set_global_seed(seed: int) -> None:
    """Set the global random seed and enable deterministic behavior as far as possible"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    # Fail explicitly if the selected environment has no deterministic kernel.
    torch.use_deterministic_algorithms(True)

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


# ==========================================
# 1. Data-Generating Mechanisms (m1, m2, m3)
# ==========================================

def generate_data(m_type, n, device, sigma):
    """
    Generate covariates and responses under the specified data-generating mechanism.

    Parameters
    ----------
    m_type : str
        Identifier of the data-generating mechanism, chosen from ``m1``, ``m2``,
        and ``m3``.
    n : int
        Sample size.
    device : torch.device
        Computation device on which the tensors are created.
    sigma : float
        Noise-level coefficient.

    Returns
    -------
    tuple
        A tuple ``(X, Y, Y_true, d)`` containing the covariates, noisy responses,
        noiseless responses, and ambient input dimension.
    """
    if m_type == 'm1':
        d = 7
        X = torch.rand(n, d, device=device)

        term1 = 1.0 / torch.tan(math.pi / (1 + torch.exp(X[:, 0] ** 2 + 2 * X[:, 1] + torch.sin(6 * X[:, 3] ** 3) - 3)))
        term2 = torch.exp(3 * X[:, 2] + 2 * X[:, 3] - 5 * X[:, 4] + torch.sqrt(X[:, 5] + 0.9 * X[:, 6] + 0.1))
        Y_true = term1 + term2
        lambda_val = 9.11

    elif m_type == 'm2':
        d = 7
        X = torch.rand(n, d, device=device)

        Y_true = 2 / (X[:, 0] + 0.008) + 3 * torch.log(X[:, 1] ** 7 * X[:, 2] + 0.1) * X[:, 3]
        lambda_val = 5.68

    elif m_type == 'm3':
        d = 10
        X = torch.rand(n, d, device=device)

        term1 = 2 * torch.log(X[:, 0] * X[:, 1] + 4 * X[:, 2] + torch.abs(torch.tan(X[:, 3])) + 0.1)
        term2 = X[:, 2] ** 4 * X[:, 4] ** 2 * X[:, 5] - X[:, 3] * X[:, 6]
        term3 = (3 * X[:, 7] ** 2 + X[:, 8] + 2) ** (0.1 + 4 * X[:, 9] ** 2)
        Y_true = term1 + term2 + term3
        lambda_val = 13.97
    else:
        raise ValueError("Unknown m_type")

    # Add noise according to the model Y = m(X) + sigma * lambda * epsilon
    #  Use sigma = 5% as the default noise level
    epsilon = torch.randn(n, device=device)
    Y = Y_true + sigma * lambda_val * epsilon

    return X, Y.unsqueeze(1), Y_true.unsqueeze(1), d


# ==========================================
# 2. Neural-X Architecture (Based on l = 0)
# ==========================================

class NeuralX_L0(nn.Module):
    """
    The first hidden layer contains ``4 * d_star * M_star`` neurons, and the second hidden layer contains ``M_star`` neurons.
    A key architectural feature is that the first and second hidden layers are not fully connected:
    each neuron in the first hidden layer is connected to exactly one neuron in the second hidden layer.
    """

    def __init__(self, d, d_star, M_star):
        super(NeuralX_L0, self).__init__()
        self.d = d
        self.d_star = d_star
        self.M_star = M_star

        # Use the sigmoid activation function
        self.activation = nn.Sigmoid()

        # First hidden layer: input dimension d and output dimension 4 * d_star * M_star
        self.layer1 = nn.Linear(d, 4 * d_star * M_star)

        # Second hidden layer: sparse connectivity
        self.layer2 = nn.Conv1d(
            in_channels=4 * d_star * M_star,
            out_channels=M_star,
            kernel_size=1,
            groups=M_star,  # Ensure that each neuron is connected only to its corresponding 4*d_star 
            bias=True
        )

        # Output layer: linear aggregation
        self.layer3 = nn.Linear(M_star, 1)

    def forward(self, x):
        x = self.layer1(x)
        x = self.activation(x)

        x = x.unsqueeze(2)
        x = self.layer2(x)
        x = x.squeeze(2)
        x = self.activation(x)

        x = self.layer3(x)
        return x

    @torch.no_grad()
    def compute_lipschitz_constant(self) -> float:
        """Compute a spectral upper bound, not the exact Lipschitz constant."""
        l_sig = 0.25  # Lipschitz constant of the sigmoid activation

        # Spectral norm of the first linear mapping
        w1 = self.layer1.weight.detach()
        norm1 = torch.linalg.matrix_norm(w1, ord=2).item()

        # The rows have disjoint supports: W2 W2^T is diagonal.
        w2_group = self.layer2.weight.detach().squeeze(-1)  # [M_star, group_width]
        norm2 = torch.linalg.vector_norm(w2_group, ord=2, dim=1).max().item()

        # Spectral norm of the output layer
        w3 = self.layer3.weight.detach()
        norm3 = torch.linalg.matrix_norm(w3, ord=2).item()

        return norm3 * l_sig * norm2 * l_sig * norm1


# ==========================================
# 3. Configuration and Utility Functions
# ==========================================

@dataclass
class ExperimentConfig:
    seed: int = 20260402
    sample_sizes: tuple = (100, 167, 279, 465, 776, 1294, 2159, 3603, 6012, 10000)
    mechanisms: tuple = ('m1', 'm2', 'm3')
    n_repeat: int = 50
    test_size: int = 100000
    sigma: float = 0.05
    epochs: int = 1000
    patience: int = 30
    min_delta: float = 1e-4
    weight_decay: float = 1e-5
    output_dir: str = str(BASE_DIR)
    repeat_ids: tuple | None = None
    device: str | None = None

    d_star_cands: tuple = (1, 2)
    M_star_cands: tuple = (2, 3, 4, 5, 6)


class SeedManager:
    """Generate stable and mutually distinct random seeds for different mechanisms,
    sample sizes, replications, and candidate models."""

    def __init__(self, base_seed: int):
        self.base_seed = int(base_seed)

    def get(self, *parts) -> int:
        val = self.base_seed
        for p in parts:
            if isinstance(p, str):
                for ch in p:
                    val = (val * 131 + ord(ch)) % (2**31 - 1)
            else:
                val = (val * 131 + int(p)) % (2**31 - 1)
        return int(val)


def make_lr(n: int) -> float:
    if n < 500:
        return 1e-3
    if n < 3000:
        return 5e-3
    return 1e-2


def clamp_parameters(model: nn.Module, alpha_val: float) -> None:
    with torch.no_grad():
        for param in model.parameters():
            param.clamp_(-alpha_val, alpha_val)


def compute_constant_baseline_mse(
     constant_value: torch.Tensor,
     Y_target: torch.Tensor
) -> float:
    """Evaluate the mean-squared error of a constant-baseline predictor on a target sample."""
    with torch.no_grad():
        mse = torch.mean((constant_value- Y_target) ** 2).item()
    return float(mse)


def compute_mse(model: nn.Module, X: torch.Tensor, Y: torch.Tensor, beta_n: float | None = None) -> float:
    model.eval()
    with torch.no_grad():
        preds = model(X)
        if beta_n is not None:
            preds = torch.clamp(preds, -beta_n, beta_n)
        return nn.MSELoss()(preds, Y).item()


# ==========================================
# 4. Train a Single Candidate Architecture and Return the Best Validation Model
# ==========================================

def train_one_candidate(
    model: nn.Module,
    X_train: torch.Tensor,
    Y_train: torch.Tensor,
    X_val: torch.Tensor,
    Y_val: torch.Tensor,
    epochs: int,
    lr: float,
    weight_decay: float,
    alpha_val: float,
    beta_n: float | None,
    patience: int,
    min_delta: float,
):
    optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=0.5,
        patience=30,
        min_lr=1e-6,
    )
    criterion = nn.MSELoss()

    best_val_mse = float('inf')
    stopping_best_val_mse = float('inf')
    best_state = copy.deepcopy(model.state_dict())
    best_epoch = None
    validation_losses, learning_rates = [], []
    patience_counter = 0

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()

        train_preds = model(X_train)
        if beta_n is not None:
            train_preds = torch.clamp(train_preds, -beta_n, beta_n)

        train_loss = criterion(train_preds, Y_train)
        train_loss.backward()
        optimizer.step()
        clamp_parameters(model, alpha_val)

        if len(Y_val) > 0:
            val_mse = compute_mse(model, X_val, Y_val, beta_n=beta_n)
        else:
            val_mse = train_loss.item()

        validation_losses.append(float(val_mse))
        learning_rates.append(float(optimizer.param_groups[0]['lr']))
        scheduler.step(val_mse)

        # Save the exact minimum independently of early stopping's tolerance.
        if val_mse < best_val_mse:
            best_val_mse = val_mse
            best_epoch = epoch + 1
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}

        # Preserve the original stopping decisions and optimization trajectory.
        if val_mse < stopping_best_val_mse - min_delta:
            stopping_best_val_mse = val_mse
            patience_counter = 0
        else:
            patience_counter += 1

        if patience_counter >= patience:
            break

    if best_epoch is None:
        raise RuntimeError('Training produced no finite validation-best model.')
    model.load_state_dict(best_state, strict=True)
    model.eval()
    model.best_fit_record = {
        'epochs_run': epoch + 1, 'selected_epoch': best_epoch,
        'best_validation_mse': float(best_val_mse),
        'stopping_reference_mse': float(stopping_best_val_mse),
        'validation_losses': validation_losses, 'learning_rates': learning_rates,
        'final_learning_rate': float(optimizer.param_groups[0]['lr']),
        'selection_rule': 'strictly smallest validation MSE; first epoch on exact ties',
        'stopping_rule': 'original min_delta and patience; separate from weight selection',
    }
    return model, best_val_mse


def checkpoint_path(output_dir, m_type, n, s):
    return Path(output_dir) / 'checkpoint' / m_type / f'n{n}s{s}.pt'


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
        digest.update(name.encode())
        digest.update(tensor_sha256(state[name]).encode())
    return digest.hexdigest()


def runtime_info(eval_device):
    eval_device = torch.device(eval_device)
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': str(np.__version__), 'pandas': str(pd.__version__),
        'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'device': str(eval_device), 'torch_threads': torch.get_num_threads(),
        'gpu_name': torch.cuda.get_device_name(eval_device) if eval_device.type == 'cuda' else None,
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'float32_matmul_precision': torch.get_float32_matmul_precision(),
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
    }


def save_test_data(output_dir, m_type, n, X_test, Y_test_true, test_seed):
    """Save exact test tensors once per sample size and shared test realization."""
    hashes = {'x': tensor_sha256(X_test), 'y_true': tensor_sha256(Y_test_true)}
    identity = hashlib.sha256(json.dumps(hashes, sort_keys=True).encode()).hexdigest()[:16]
    path = Path(output_dir) / 'checkpoint' / m_type / f'test_n{n}_{identity}.pt'
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        torch.save({'test_inputs': X_test.detach().cpu(), 'test_truth': Y_test_true.detach().cpu(),
                    'hashes': hashes, 'test_seed': int(test_seed)}, path)
    return path, hashes


class ClippedPredictor(nn.Module):
    """The same output-clipped estimator used for the reported MSEs."""
    def __init__(self, network, beta_n):
        super().__init__()
        self.network = network
        self.beta_n = beta_n

    def forward(self, x):
        value = self.network(x)
        return torch.clamp(value, -self.beta_n, self.beta_n) if self.beta_n is not None else value


def load_saved_model(path, eval_device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['experiment'] != 'Neural-X-L0' or checkpoint['model_source'] != 'validation_best':
        raise ValueError('Expected a validation-best Neural-X checkpoint.')
    if model_state_sha256(checkpoint['model_state_dict']) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    model = NeuralX_L0(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    predictor = ClippedPredictor(model, checkpoint['beta_n'])
    return predictor.to(eval_device).eval().requires_grad_(False), checkpoint


def load_test_data(path, checkpoint):
    data_path = Path(path).parent / checkpoint['test_data_file']
    payload = torch.load(data_path, map_location='cpu', weights_only=True)
    for key, tensor in (('x', payload['test_inputs']), ('y_true', payload['test_truth'])):
        if tensor_sha256(tensor) != checkpoint['test_data_hashes'][key]:
            raise ValueError('Saved test-data hash mismatch.')
    return payload['test_inputs'], payload['test_truth']


# ==========================================
# 5. Main Experimental Procedure
# ==========================================

def run_experiment(cfg: ExperimentConfig) -> None:
    set_global_seed(cfg.seed)
    device = torch.device(cfg.device or ('cuda' if torch.cuda.is_available() else 'cpu'))
    print(f"Current device configured to: {device}")

    seed_manager = SeedManager(cfg.seed)

    for m_type in cfg.mechanisms:
        mechanism_dir = os.path.join(cfg.output_dir, 'perf', m_type)
        os.makedirs(mechanism_dir, exist_ok=True)

        for n in cfg.sample_sizes:
            if math.ceil(4 * n / 5) >= n:
                raise ValueError('The original 4:1 split needs n >= 5 for a nonempty validation set.')
            lr = make_lr(n)
            alpha_val = max(1.0, math.log(n))
            beta_n = 5.0 * math.log(n)

            # Fix the test set for the current (m_type, n) pair so that all replications under the same scenario share the same test sample
            test_seed = seed_manager.get('test', m_type, n)
            set_global_seed(test_seed)
            X_test, Y_test_noisy, Y_test_true, d = generate_data(m_type, cfg.test_size, device=device, sigma=cfg.sigma)
            test_path, test_hashes = save_test_data(cfg.output_dir, m_type, n, X_test, Y_test_true, test_seed)

            repetitions = cfg.repeat_ids if cfg.repeat_ids is not None else range(1, cfg.n_repeat + 1)
            for s in repetitions:
                repeat_seed = seed_manager.get('repeat', m_type, n, s)
                set_global_seed(repeat_seed)
                X_full, Y_full_noisy, Y_full_true, _ = generate_data(m_type, n, device=device, sigma=cfg.sigma)

                n_train = math.ceil(4 * n / 5)
                X_train, Y_train = X_full[:n_train], Y_full_noisy[:n_train]
                X_val, Y_val = X_full[n_train:], Y_full_noisy[n_train:]

                best_val_global = float('inf')
                best_model = None
                best_cfg = None
                candidate_records = []


                for d_star in cfg.d_star_cands:
                    if d_star > d:
                        continue
                    for M_star in cfg.M_star_cands:
                        candidate_seed = seed_manager.get('candidate', m_type, n, s, 0, d_star, M_star)
                        set_global_seed(candidate_seed)

                        model = NeuralX_L0(
                            d=d,
                            d_star=d_star,
                            M_star=M_star
                        ).to(device)

                        model, val_mse = train_one_candidate(
                            model=model,
                            X_train=X_train,
                            Y_train=Y_train,
                            X_val=X_val,
                            Y_val=Y_val,
                            epochs=cfg.epochs,
                            lr=lr,
                            weight_decay=cfg.weight_decay,
                            alpha_val=alpha_val,
                            beta_n=beta_n,
                            patience=cfg.patience,
                            min_delta=cfg.min_delta,
                        )

                        candidate_records.append({
                            'd_star': d_star, 'M_star': M_star, 'seed': candidate_seed,
                            'best_validation_mse': float(val_mse),
                            'selected_epoch': model.best_fit_record['selected_epoch'],
                            'epochs_run': model.best_fit_record['epochs_run'],
                        })

                        if val_mse < best_val_global:
                            best_val_global = val_mse
                            best_model = copy.deepcopy(model)
                            best_cfg = {
                                'l': 0,
                                'd_star': d_star,
                                'M_star': M_star,
                            }

                if best_model is None or best_cfg is None:
                    raise RuntimeError(f"No valid model found for {m_type}, n={n}, repeat={s}")

                #  Compute the training and test errors using the best validation model
                train_mse = compute_mse(best_model, X_train, Y_train, beta_n=beta_n)
                test_mse = compute_mse(best_model, X_test, Y_test_true, beta_n=beta_n)

                # Spectral upper bound for the selected model, also valid after output clipping
                lipschitz = best_model.compute_lipschitz_constant()

                # Constant baseline
                constant_baseline = torch.mean(Y_train)
                train_const_mse = compute_constant_baseline_mse(constant_baseline, Y_train)
                test_const_mse = compute_constant_baseline_mse(constant_baseline, Y_test_true)

                train_error = train_mse / train_const_mse if train_const_mse > 0 else float('nan')
                test_error = test_mse / test_const_mse if test_const_mse > 0 else float('nan')

                # Save the selected state and reproducibility record before the metric CSV.
                state = {name: value.detach().cpu().clone() for name, value in best_model.state_dict().items()}
                path = checkpoint_path(cfg.output_dir, m_type, n, s)
                metadata = {
                    'format_version': 1, 'experiment': 'Neural-X-L0',
                    'model_source': 'validation_best', 'mechanism': m_type, 'n': n, 's': s,
                    'model_config': {'d': d, 'd_star': best_cfg['d_star'], 'M_star': best_cfg['M_star']},
                    'model_state_sha256': model_state_sha256(state), 'checkpoint_file': path.name,
                    'selected_epoch': best_model.best_fit_record['selected_epoch'],
                    'best_validation_mse': float(best_val_global), 'epoch_numbering': '1-based',
                    'base_seed': cfg.seed, 'repeat_seed': repeat_seed, 'test_seed': test_seed,
                    'candidate_seed': seed_manager.get('candidate', m_type, n, s, 0, best_cfg['d_star'], best_cfg['M_star']),
                    'holder_seed': seed_manager.get('holder', m_type, n, s),
                    'configuration': asdict(cfg), 'training_record': best_model.best_fit_record,
                    'candidate_records': candidate_records,
                    'input_domain': {'type': 'box', 'lower': 0.0, 'upper': 1.0, 'dimension': d},
                    'test_data_file': test_path.name, 'test_data_hashes': test_hashes,
                    'training_data_hashes': {'x_full': tensor_sha256(X_full), 'y_full_noisy': tensor_sha256(Y_full_noisy)},
                    'n_train': n_train, 'n_validation': n - n_train,
                    'beta_n': float(beta_n), 'alpha_val': float(alpha_val), 'learning_rate': float(lr),
                    'prediction_function': 'clamp(network(x), -beta_n, beta_n)',
                    'spectral_formula': '||W3||_2 * max_j ||w2_j||_2 * ||W1||_2 / 16',
                    'spectral_scope': 'raw-input upper bound for both the raw and output-clipped network',
                    'metrics': {'train_error': float(train_error), 'test_error': float(test_error), 'lipschitz': float(lipschitz)},
                    'error_components': {'train_mse': train_mse, 'train_const_mse': train_const_mse,
                                         'test_mse': test_mse, 'test_const_mse': test_const_mse,
                                         'baseline_constant': float(constant_baseline.item())},
                    'error_definition': 'original constant-baseline-normalized MSE; noisy train and noiseless test targets',
                    'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
                }
                path.parent.mkdir(parents=True, exist_ok=True)
                torch.save({'model_state_dict': state, **metadata}, path)
                path.with_suffix('.json').write_text(json.dumps(metadata, indent=2, sort_keys=True), encoding='utf-8')

                result_df = pd.DataFrame(
                    [[n, train_error, test_error, lipschitz]],
                    columns=['sample_size', 'train_error', 'test_error', 'lipschitz']
                )

                save_path = os.path.join(mechanism_dir, f'n{n}s{s}.csv')
                result_df.to_csv(save_path, index=False)

                print(
                    f"[{m_type}] n={n}, s={s}, "
                    f"Train error={train_error:.6f}, Test error={test_error:.6f}, "
                    f"Spectral upper bound={lipschitz:.6f}"
                )


def main():
    defaults = ExperimentConfig()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mechanisms', nargs='+', choices=MECHANISMS, default=list(defaults.mechanisms))
    parser.add_argument('--n', nargs='+', type=int, default=list(defaults.sample_sizes))
    parser.add_argument('--s', nargs='+', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=defaults.n_repeat)
    parser.add_argument('--epochs', type=int, default=defaults.epochs)
    parser.add_argument('--test-size', type=int, default=defaults.test_size)
    parser.add_argument('--seed', type=int, default=defaults.seed)
    parser.add_argument('--sigma', type=float, default=defaults.sigma)
    parser.add_argument('--patience', type=int, default=defaults.patience)
    parser.add_argument('--min-delta', type=float, default=defaults.min_delta)
    parser.add_argument('--weight-decay', type=float, default=defaults.weight_decay)
    parser.add_argument('--d-star', nargs='+', type=int, default=list(defaults.d_star_cands))
    parser.add_argument('--M-star', nargs='+', type=int, default=list(defaults.M_star_cands))
    parser.add_argument('--device', default=None)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    args = parser.parse_args()
    if args.epochs < 1 or args.test_size < 1:
        raise ValueError('Epoch and test-set counts must be positive.')
    config = ExperimentConfig(seed=args.seed, sample_sizes=tuple(args.n), mechanisms=tuple(args.mechanisms),
                              n_repeat=args.repeats, test_size=args.test_size, sigma=args.sigma, epochs=args.epochs,
                              patience=args.patience, min_delta=args.min_delta, weight_decay=args.weight_decay,
                              output_dir=str(args.output_dir), repeat_ids=tuple(args.s) if args.s else None,
                              d_star_cands=tuple(args.d_star), M_star_cands=tuple(args.M_star), device=args.device)
    run_experiment(config)


if __name__ == '__main__':
    main()
