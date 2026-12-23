"""Train AdaptiveDNN and save the FINAL epoch selected by the user."""
import os
import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from dataclasses import dataclass, asdict


# ============================================================
# 0. Global Configuration
# ============================================================
@dataclass
class Config:
    # Data configuration
    D: int = 128                    # Ambient dimension
    d: int = 16                     # Intrinsic dimension
    sigma: float = math.sqrt(0.1)   # Noise standard deviation (variance = 0.1)
    n_list: tuple = (100, 123, 152, 187, 231, 285, 351, 433, 534, 658, 811, 1000)
    n_test: int = 5000
    repeats: int = 50

    # Random seed
    base_seed: int = 20260409

    # Network architecture: 4-layer network (3 hidden layers + 1 output layer)
    hidden_dims: tuple = (128, 128, 128)
    activation_lipschitz: float = 1.0   

    # Training hyperparameters
    epochs: int = 500
    batch_size: int = 64
    lr: float = 1e-3
    adam_betas: tuple = (0.9, 0.999)
    weight_decay: float = 1e-5

    # Learning-rate schedule
    scheduler_step_size: int = 100
    scheduler_gamma: float = 0.5

    # Truncated-estimator parameter
    clip_bound: float = 10.0

    # Initialization: standard Gaussian distribution
    init_mean: float = 0.0
    init_std: float = 0.01

    # Result saving
    save_dir: str = "./perf"

    device: str = "cuda" if torch.cuda.is_available() else "cpu"


CFG = Config()
BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# 1. Computation Device and Random-Seed Configuration
# ==========================================
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Current computation device: {device}")


def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_run_seed(base_seed: int, n: int, s: int) -> int:
    """
    Assign a unique and fixed random seed to each pair (n, s)
    """
    return int(base_seed + 100000 * n + s)


# ==========================================
# 2. Data Generation
# ==========================================
def sample_on_embedded_sphere(n: int, D: int, d: int, rng: np.random.Generator) -> np.ndarray:
    """
    Generate covariates embedded in ``[0,1]^D``.

    The first ``d`` coordinates are sampled from the unit sphere and then
    shifted and rescaled to lie in ``[0,1]``, whereas the remaining
    ``D-d`` coordinates are fixed at 0.5.
    """
    z = rng.normal(size=(n, d))
    z_norm = np.linalg.norm(z, axis=1, keepdims=True)
    z = z / np.clip(z_norm, 1e-12, None)

    x = np.full((n, D), 0.5, dtype=np.float32)
    x[:, :d] = 0.5 + 0.5 * z.astype(np.float32)
    return x


def f_0(x):
    D_dim = x.shape[1]
    term1 = np.sum(x[:, :-1] * x[:, 1:], axis=1) / (D_dim - 1)
    mask_lt_05 = (x <= 0.5).astype(float)
    term2 = np.sum(2 * np.sin(2 * np.pi * x) * mask_lt_05, axis=1) / D_dim
    mask_gt_05 = (x > 0.5).astype(float)
    sqrt2_minus_1 = np.sqrt(2) - 1
    coef = 4 * np.pi / sqrt2_minus_1
    const_term = np.pi * sqrt2_minus_1
    term3 = np.sum((coef * (x - 1 / np.sqrt(2)) ** 2 - const_term) * mask_gt_05, axis=1) / D_dim
    return (term1 + term2 + term3).astype(np.float32)


def generate_dataset(n: int, cfg: Config, seed: int):
    rng = np.random.default_rng(seed)

    x = sample_on_embedded_sphere(n=n, D=cfg.D, d=cfg.d, rng=rng)
    y_true = f_0(x)
    noise = rng.normal(loc=0.0, scale=cfg.sigma, size=n).astype(np.float32)
    y_obs = y_true + noise

    return x, y_true, y_obs


# ==========================================
# 3. Neural Network Architecture
# ==========================================
class AdaptiveDNN(nn.Module):
    def __init__(self, input_dim: int, hidden_dims=(128, 128, 128), clip_bound: float = 10.0):
        super().__init__()
        dims = [input_dim] + list(hidden_dims) + [1]

        layers = []
        for i in range(len(dims) - 2):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(dims[-2], dims[-1]))

        self.net = nn.Sequential(*layers)
        self.clip_bound = clip_bound

    def forward_raw(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.forward_raw(x)
        return torch.clamp(out, min=-self.clip_bound, max=self.clip_bound)


# ============================================================
# 4. Gaussian Initialization
# ============================================================
def init_weights_normal(model: nn.Module, mean: float = 0.0, std: float = 0.01) -> None:
    """
     Initialize linear weights from a Gaussian distribution and set biases to zero.

    Parameters
    ----------
    model : nn.Module
        Neural network model to be initialized.
    mean : float, optional
        Mean of the Gaussian initialization.
    std : float, optional
        Standard deviation of the Gaussian initialization.
    """
    for module in model.modules():
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=mean, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)


# ============================================================
# 5. Utility Functions
# ============================================================
def make_loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, seed: int):
    x_tensor = torch.tensor(x, dtype=torch.float32)
    y_tensor = torch.tensor(y, dtype=torch.float32)

    dataset = torch.utils.data.TensorDataset(x_tensor, y_tensor)

    generator = torch.Generator()
    generator.manual_seed(seed)

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=False,
        generator=generator,
        num_workers=0,
    )
    return loader


@torch.no_grad()
def compute_lipschitz_constant(model: nn.Module, activation_lipschitz: float = 1.0) -> float:
    lipschitz = 1.0
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            w = layer.weight.detach()
            sigma = torch.linalg.matrix_norm(w, ord=2).item()
            lipschitz *= sigma
        elif isinstance(layer, nn.ReLU):
            lipschitz *= activation_lipschitz
    return float(lipschitz)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def checkpoint_path(output_dir, n, s):
    return Path(output_dir) / 'checkpoint' / f'n{n}s{s}.pt'


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def array_sha256(array):
    array = np.ascontiguousarray(array)
    digest = hashlib.sha256(f'{array.dtype}|{array.shape}\n'.encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def model_state_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(f'{name}|{tensor.dtype}|{tuple(tensor.shape)}\n'.encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def runtime_info(device):
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': str(np.__version__), 'pandas': str(pd.__version__),
        'torch': str(torch.__version__), 'cuda': torch.version.cuda,
        'device': str(device), 'torch_threads': torch.get_num_threads(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
    }


def load_saved_model(path, device='cpu'):
    """Load all parameters from the training checkpoint without fitting a model."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['model_source'] != 'final_epoch':
        raise ValueError('Expected a final-epoch checkpoint from the paired training script.')
    cfg = Config(**checkpoint['config'])
    state = checkpoint['model_state_dict']
    if model_state_sha256(state) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    model = AdaptiveDNN(cfg.D, cfg.hidden_dims, cfg.clip_bound)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), checkpoint


def regenerate_test_data(checkpoint):
    """Recreate exactly the test data used by the training script."""
    cfg = Config(**checkpoint['config'])
    data = generate_dataset(cfg.n_test, cfg, checkpoint['test_seed'])
    for key, array in zip(('x', 'y_true', 'y_obs'), data):
        if array_sha256(array) != checkpoint['data_hashes']['test'][key]:
            raise ValueError('Regenerated test data differ from the saved record; check code and versions.')
    return data


# ==========================================
# 6. Error Computation
# ==========================================
@torch.no_grad()
def compute_overall_mse(model: nn.Module, x: np.ndarray, y: np.ndarray, device: str, clip_bound: float = None) -> float:
    model.eval()
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device)
    y_tensor = torch.tensor(y, dtype=torch.float32, device=device)
    pred = model.forward_raw(x_tensor)
    if clip_bound is not None:
        pred = torch.clamp(pred, min=-clip_bound, max=clip_bound)

    mse = torch.mean((pred - y_tensor) ** 2).item()
    return float(mse)


@torch.no_grad()
def compute_clip_ratio(
    model: nn.Module,
    x: np.ndarray,
    device: str,
    clip_bound: float
) -> float:
    """
    Compute the proportion of raw outputs that exceed the truncation boundary
    """
    model.eval()
    x_tensor = torch.tensor(x, dtype=torch.float32, device=device)
    raw_pred = model.forward_raw(x_tensor)
    ratio = ((raw_pred >= clip_bound) | (raw_pred <= -clip_bound)).float().mean().item()
    return float(ratio)


# ==========================================
# 7. Single-Run Training Procedure
# ==========================================
def train_one_model(n: int, s: int, cfg: Config, output_dir=BASE_DIR):
    seed = make_run_seed(cfg.base_seed, n, s)
    set_global_seed(seed)

    # ---------- Data ----------
    x_train, y_train_true, y_train_obs = generate_dataset(n=n, cfg=cfg, seed=seed)
    x_test, y_test_true, y_test_obs = generate_dataset(n=cfg.n_test, cfg=cfg, seed=seed + 999999)

    # ---------- DataLoader ----------
    train_loader = make_loader(
        x=x_train,
        y=y_train_obs,  # Fit the noisy responses during training.
        batch_size=min(cfg.batch_size, n),
        shuffle=True,
        seed=seed + 123
    )

    # ---------- Model ----------
    model = AdaptiveDNN(
        input_dim=cfg.D,
        hidden_dims=cfg.hidden_dims,
        clip_bound=cfg.clip_bound
    ).to(cfg.device)

    # Apply explicit Gaussian initialization
    init_weights_normal(
        model,
        mean=cfg.init_mean,
        std=cfg.init_std
    )

    optimizer = optim.Adam(
        model.parameters(),
        lr=cfg.lr,
        betas=(0.9, 0.999),
        weight_decay=cfg.weight_decay
    )

    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=cfg.scheduler_step_size,
        gamma=cfg.scheduler_gamma
    )
    criterion = nn.MSELoss()

    # ---------- Fixed-Epoch Training ----------
    model.train()
    for epoch in range(cfg.epochs):
        for xb, yb in train_loader:
            
            xb = xb.to(cfg.device)
            yb = yb.to(cfg.device)

            optimizer.zero_grad()
            pred = model.forward_raw(xb)  
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # ---------- Overall Errors Evaluated at the Final Model ----------
    train_mse = compute_overall_mse(model, x_train, y_train_true, cfg.device, clip_bound=None)
    test_mse = compute_overall_mse(model, x_test, y_test_true, cfg.device, clip_bound=cfg.clip_bound)

    train_clip_ratio = compute_clip_ratio(
        model=model,
        x=x_train,
        device=cfg.device,
        clip_bound=cfg.clip_bound
    )

    test_clip_ratio = compute_clip_ratio(
        model=model,
        x=x_test,
        device=cfg.device,
        clip_bound=cfg.clip_bound
    )

    # ---------- Lipschitz constant ----------
    lipschitz = compute_lipschitz_constant(model, activation_lipschitz=cfg.activation_lipschitz)

    # ---------- Save the Same Final Model and Its Metrics ----------
    output_dir = Path(output_dir)
    result = {
        "n": n,
        "train_mse": train_mse,
        "test_mse": test_mse,
        "lipschitz": lipschitz,
    }
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    path = checkpoint_path(output_dir, n, s)
    data_hashes = {
        'train': {key: array_sha256(value) for key, value in zip(
            ('x', 'y_true', 'y_obs'), (x_train, y_train_true, y_train_obs))},
        'test': {key: array_sha256(value) for key, value in zip(
            ('x', 'y_true', 'y_obs'), (x_test, y_test_true, y_test_obs))},
    }
    metadata = {
        'format_version': 1, 'n': n, 's': s, 'config': asdict(cfg),
        'model_source': 'final_epoch', 'selected_epoch': cfg.epochs, 'epoch_numbering': '1-based',
        'run_seed': seed, 'test_seed': seed + 999999, 'shuffle_seed': seed + 123,
        'model_state_sha256': model_state_sha256(state), 'checkpoint_file': path.name,
        'data_hashes': data_hashes, 'metrics': result,
        'train_error_definition': 'MSE(raw network output, noiseless training target)',
        'test_error_definition': 'MSE(truncated network output, noiseless test target)',
        'train_clip_ratio': train_clip_ratio, 'test_clip_ratio': test_clip_ratio,
        'spectral_formula': 'product of Linear spectral norms and ReLU Lipschitz factors',
        'output_clamp_lipschitz': 1.0, 'spectral_arithmetic': 'original torch.linalg.matrix_norm(ord=2)',
        'spectral_scope': 'global Euclidean upper bound for raw and truncated outputs',
        'empirical_input_domain': '[0,1]^D',
        'data_support': 'shifted/rescaled unit sphere in the first d coordinates; remaining coordinates 0.5',
        'environment': runtime_info(cfg.device), 'script_sha256': file_sha256(__file__),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state, **metadata}, path)
    path.with_suffix('.json').write_text(json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8')
    perf_dir = output_dir / 'perf'
    perf_dir.mkdir(parents=True, exist_ok=True)
    save_path = perf_dir / f'n{n}s{s}.csv'
    pd.DataFrame([result]).to_csv(save_path, index=False)

    print(
        f"n={n}, s={s} | "
        f"train_mse={train_mse:.6f}, "
        f"test_mse={test_mse:.6f}, "
        f"L={lipschitz:.6e}"
    )

    return result


# ============================================================
# 8. Main Program
# ============================================================
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, nargs='+', default=list(CFG.n_list))
    parser.add_argument('--s', type=int, nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=CFG.repeats)
    parser.add_argument('--epochs', type=int, default=CFG.epochs)
    parser.add_argument('--n-test', type=int, default=CFG.n_test)
    parser.add_argument('--device', default=CFG.device)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    args = parser.parse_args()
    cfg = Config(epochs=args.epochs, n_test=args.n_test, repeats=args.repeats, device=args.device)
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    print("Using device:", cfg.device)
    for n in args.n:
        print(f"\n===== Sample size n = {n} =====")
        for s in repetitions:
            train_one_model(n=n, s=s, cfg=cfg, output_dir=args.output_dir)

    print(f"\nAll done. Each repetition has been saved separately.")


if __name__ == "__main__":
    main()
