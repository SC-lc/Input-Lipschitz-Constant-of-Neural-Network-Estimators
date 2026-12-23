"""Train BDDNet and save the FINAL trained model for all later measurements."""
import os
import argparse
import hashlib
import json
from pathlib import Path
import platform
import random
from typing import Tuple, List

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal
import scipy

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


# ============================================================
# 0. Global Configuration
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

STRICT_REPRODUCIBLE = True
if STRICT_REPRODUCIBLE:
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
else:
    torch.backends.cudnn.benchmark = True

# Model (TN) parameters
D0 = 2
DIM = 2 * D0
RHO = 0.1
A = 1.0

WIDTH_VEC = [DIM, 128, 128, 128]

# Adaptive learning-rate parameters
BASE_N = 100
BASE_LR = 1e-3
LR_ALPHA = 0.15
MIN_LR = 2e-4

WEIGHT_DECAY = 0.0
EPOCHS = 100

# CosineAnnealingLR parameters
COSINE_MIN_LR_RATIO = 0.2

# Test-set size
N_TEST = 5000

# Training sample sizes to be investigated
CAND_N = [100, 152, 231, 351, 534, 811, 1233, 1874, 2848, 4329, 6579, 10000]

# Number of replications
N_REPEATS = 50

# Monte Carlo sample size used for estimating the truncation constant
MC_TRUNC_SAMPLES = 300000

# Output directory
SAVE_DIR = "./perf"
BASE_DIR = Path(__file__).resolve().parent


# ============================================================
# 1. Adaptive Learning Rate
# ============================================================

def get_adaptive_lr(n: int) -> float:
    """
    Compute the adaptive learning rate as a function of the training sample size.

    The learning rate decreases gradually with ``n`` according to
    ``lr(n) = BASE_LR * (n / BASE_N)^(-LR_ALPHA)``, with ``MIN_LR`` imposed as
    a lower bound.
    """
    lr = BASE_LR * (n / BASE_N) ** (-LR_ALPHA)
    lr = max(MIN_LR, lr)
    return float(lr)


# ============================================================
# 2. Random Seeds
# ============================================================

def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ============================================================
# 3. Model (TN): truncated Gaussian Sampling
# ============================================================

def make_sigma_rho(rho: float = RHO, d0: int = D0) -> np.ndarray:
    """
    Construct the covariance matrix ``Sigma(rho)`` used in the paper.

    The matrix has dimension ``2*d0``. Whenever ``|i-j| = d0``, the covariance
    equals ``rho``; all remaining off-diagonal entries are zero.
    """
    d = 2 * d0
    Sigma = np.eye(d, dtype=np.float64)
    for i in range(d):
        j = i + d0
        if j < d:
            Sigma[i, j] = rho
            Sigma[j, i] = rho
    return Sigma


SIGMA_P = np.eye(DIM, dtype=np.float64)
SIGMA_Q = make_sigma_rho(RHO, D0)

MVN_P = multivariate_normal(mean=np.zeros(DIM), cov=SIGMA_P)
MVN_Q = multivariate_normal(mean=np.zeros(DIM), cov=SIGMA_Q)


def sample_truncated_gaussian(
    n: int,
    cov: np.ndarray,
    a: float = A,
    batch_factor: int = 2,
) -> np.ndarray:

    d = cov.shape[0]
    out = []

    while len(out) < n:
        m = max(batch_factor * (n - len(out)), 1024)
        x = np.random.multivariate_normal(
            mean=np.zeros(d, dtype=np.float64),
            cov=cov,
            size=m
        )
        keep = np.max(np.abs(x), axis=1) <= a
        kept = x[keep]
        out.extend(kept.tolist())

    return np.asarray(out[:n], dtype=np.float32)


# ============================================================
# 4. Truncation-Normalization Constant Correction
# ============================================================

def estimate_log_trunc_prob(
    cov: np.ndarray,
    a: float = A,
    n_mc: int = MC_TRUNC_SAMPLES,
    seed: int = 12345,
) -> float:
    """
    Estimate the logarithm of the truncation probability by Monte Carlo.

    Specifically, this routine estimates ``log P(||Z||_inf <= a)`` for ``Z ~ N(0, cov)``.
    """
    rng = np.random.default_rng(seed)
    d = cov.shape[0]

    x = rng.multivariate_normal(
        mean=np.zeros(d, dtype=np.float64),
        cov=cov,
        size=n_mc
    )
    prob = np.mean(np.max(np.abs(x), axis=1) <= a)

    prob = max(prob, 1e-300)
    return float(np.log(prob))


LOG_TRUNC_P = estimate_log_trunc_prob(SIGMA_P, A, MC_TRUNC_SAMPLES, seed=20260411)
LOG_TRUNC_Q = estimate_log_trunc_prob(SIGMA_Q, A, MC_TRUNC_SAMPLES, seed=20260412)
LOG_TRUNC_CONST = LOG_TRUNC_P - LOG_TRUNC_Q


# ============================================================
# 5. True Log-Density Ratio of Model (TN)
# ============================================================

def true_log_density_ratio_tn(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    n = z.shape[0]

    log_q = MVN_Q.logpdf(z)
    log_p = MVN_P.logpdf(z)

    in_support = (np.max(np.abs(z), axis=1) <= A)

    out = np.full(n, -np.inf, dtype=np.float64)
    out[in_support] = log_q[in_support] - log_p[in_support] + LOG_TRUNC_CONST
    return out.astype(np.float32)


# ============================================================
# 6. Network Architecture
# ============================================================

class BDDNet(nn.Module):
    def __init__(self, input_dim: int, width_vec: List[int]):
        super().__init__()
        layers = []
        for i in range(len(width_vec) - 1):
            layers.append(nn.Linear(width_vec[i], width_vec[i + 1]))
            layers.append(nn.ReLU())
        layers.append(nn.Linear(width_vec[-1], 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# ============================================================
# 7. Logistic Bregman Loss
# ============================================================

def logistic_bregman_loss(d_p: torch.Tensor, d_q: torch.Tensor) -> torch.Tensor:
    loss_p = torch.nn.functional.softplus(d_p).mean()     # log(1 + exp(d_p))
    loss_q = torch.nn.functional.softplus(-d_q).mean()    # log(1 + exp(-d_q))
    return loss_p + loss_q


@torch.no_grad()
def compute_empirical_bregman_on_train(
    model: nn.Module,
    x_p_train: np.ndarray,
    x_q_train: np.ndarray,
    seed: int,
) -> float:
    model.eval()

    x_p_tensor = torch.from_numpy(x_p_train)
    x_q_tensor = torch.from_numpy(x_q_train)

    dataset_p = TensorDataset(x_p_tensor)
    dataset_q = TensorDataset(x_q_tensor)

    batch_size = 64

    g_p = torch.Generator()
    g_q = torch.Generator()
    g_p.manual_seed(seed + 1)
    g_q.manual_seed(seed + 2)

    loader_p = DataLoader(
        dataset_p,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=g_p
    )
    loader_q = DataLoader(
        dataset_q,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=g_q
    )

    loss_sum = 0.0
    n_batches = 0

    iter_p = iter(loader_p)
    iter_q = iter(loader_q)
    num_steps = max(len(loader_p), len(loader_q))

    for _ in range(num_steps):
        try:
            batch_p = next(iter_p)[0].to(DEVICE)
        except StopIteration:
            iter_p = iter(loader_p)
            batch_p = next(iter_p)[0].to(DEVICE)

        try:
            batch_q = next(iter_q)[0].to(DEVICE)
        except StopIteration:
            iter_q = iter(loader_q)
            batch_q = next(iter_q)[0].to(DEVICE)

        d_p = model(batch_p)
        d_q = model(batch_q)
        loss = logistic_bregman_loss(d_p, d_q)

        loss_sum += loss.item()
        n_batches += 1

    return float(loss_sum / n_batches) if n_batches > 0 else 0.0


# ============================================================
# 8. Model Training
# ============================================================

def train_one_model(
    x_p_train: np.ndarray,
    x_q_train: np.ndarray,
    seed: int,
) -> Tuple[nn.Module, float, float, List[float]]:

    setup_seed(seed)
    n = len(x_p_train)
    lr_init = get_adaptive_lr(n)

    model = BDDNet(input_dim=DIM, width_vec=WIDTH_VEC).to(DEVICE)

    init_empirical_loss = compute_empirical_bregman_on_train(
        model=model,
        x_p_train=x_p_train,
        x_q_train=x_q_train,
        seed=seed
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=lr_init,
        weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=EPOCHS,
        eta_min=lr_init * COSINE_MIN_LR_RATIO
    )

    x_p_tensor = torch.from_numpy(x_p_train)
    x_q_tensor = torch.from_numpy(x_q_train)

    dataset_p = TensorDataset(x_p_tensor)
    dataset_q = TensorDataset(x_q_tensor)

    batch_size = 64

    g_p = torch.Generator()
    g_q = torch.Generator()
    g_p.manual_seed(seed + 1)
    g_q.manual_seed(seed + 2)

    loader_p = DataLoader(
        dataset_p,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=g_p
    )
    loader_q = DataLoader(
        dataset_q,
        batch_size=batch_size,
        shuffle=True,
        drop_last=False,
        generator=g_q
    )

    epoch_empirical_losses = []
    model.train()
    for _ in range(EPOCHS):
        iter_p = iter(loader_p)
        iter_q = iter(loader_q)
        num_steps = max(len(loader_p), len(loader_q))

        epoch_loss_sum = 0.0
        epoch_batches = 0

        for _ in range(num_steps):
            try:
                batch_p = next(iter_p)[0].to(DEVICE)
            except StopIteration:
                iter_p = iter(loader_p)
                batch_p = next(iter_p)[0].to(DEVICE)

            try:
                batch_q = next(iter_q)[0].to(DEVICE)
            except StopIteration:
                iter_q = iter(loader_q)
                batch_q = next(iter_q)[0].to(DEVICE)

            optimizer.zero_grad()
            d_p = model(batch_p)
            d_q = model(batch_q)
            loss = logistic_bregman_loss(d_p, d_q)
            loss.backward()
            optimizer.step()

            epoch_loss_sum += loss.item()
            epoch_batches += 1

        scheduler.step()
        epoch_avg_loss = epoch_loss_sum / epoch_batches if epoch_batches > 0 else 0.0
        epoch_empirical_losses.append(float(epoch_avg_loss))

    return model, lr_init, init_empirical_loss, epoch_empirical_losses


# ============================================================
# 9. Relative Training-Improvement Metric
# ============================================================

def compute_relative_training_improvement(
    init_empirical_loss: float,
    epoch_empirical_losses: List[float]
) -> Tuple[float, float]:

    if len(epoch_empirical_losses) == 0:
        return 0.0, 0.0

    avg_process_error = float(np.mean(epoch_empirical_losses))

    if init_empirical_loss > 0:
        relative_train_improvement = 1.0 - avg_process_error / init_empirical_loss
    else:
        relative_train_improvement = np.nan

    return avg_process_error, float(relative_train_improvement)



# ============================================================
# 10. Test Error: Overall MSE on the Entire Test Set
# ============================================================

@torch.no_grad()
def compute_full_test_mse(
    model: nn.Module,
    x_test: np.ndarray,
    d_star_test: np.ndarray,
) -> float:
    model.eval()

    x_test_t = torch.from_numpy(x_test).to(DEVICE)
    d_hat = model(x_test_t).squeeze(1).cpu().numpy()

    mse = np.mean((d_hat - d_star_test) ** 2)
    return float(mse)


# ============================================================
# 11. Lipschitz Constant: Product of Linear-Layer Spectral Norms
# ============================================================

@torch.no_grad()
def compute_model_lipschitz_constant(model: nn.Module) -> float:
    model.eval()
    lipschitz = 1.0

    for module in model.modules():
        if isinstance(module, nn.Linear):
            w = module.weight.detach()
            sigma_max = torch.linalg.matrix_norm(w, ord=2).item()
            lipschitz *= sigma_max
        elif isinstance(module, nn.ReLU):
            lipschitz *= 1.0

    return float(lipschitz)


@torch.no_grad()
def compute_final_training_error(model, x_p_train, x_q_train, batch_size=64):
    """Compute the final logistic training loss; retain the legacy function name."""
    model.eval()
    result = 0.0
    for inputs, sign in ((x_p_train, 1.0), (x_q_train, -1.0)):
        total = 0.0
        for start in range(0, len(inputs), batch_size):
            x = torch.from_numpy(inputs[start:start + batch_size]).to(DEVICE)
            values = torch.nn.functional.softplus(sign * model(x))
            total += values.double().sum().item()
        result += total / len(inputs)
    return float(result)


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


def pack_numpy_rng_state():
    algorithm, keys, position, has_gauss, cached_gaussian = np.random.get_state()
    return {'algorithm': algorithm, 'keys': keys.tolist(), 'position': int(position),
            'has_gauss': int(has_gauss), 'cached_gaussian': float(cached_gaussian)}


def runtime_info(device):
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': str(np.__version__), 'pandas': str(pd.__version__),
        'scipy': str(scipy.__version__), 'torch': str(torch.__version__),
        'cuda': torch.version.cuda, 'device': str(device), 'torch_threads': torch.get_num_threads(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
    }


def load_saved_model(path, device='cpu'):
    """Load the recorded final weights; do not generate or fit another model."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['experiment'] != 'BDD' or checkpoint['model_source'] != 'final_epoch':
        raise ValueError('Expected a final BDD checkpoint from the paired training script.')
    state = checkpoint['model_state_dict']
    if model_state_sha256(state) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    model = BDDNet(checkpoint['data_config']['dim'], checkpoint['model_config']['width_vec'])
    model.load_state_dict(state, strict=True)
    return model.to(device).eval().requires_grad_(False), checkpoint


def regenerate_test_data(checkpoint):
    """Replay the original rejection sampler from the state before test sampling."""
    config, state = checkpoint['data_config'], checkpoint['test_rng_state']
    rng = np.random.RandomState(0)
    rng.set_state((state['algorithm'], np.asarray(state['keys'], dtype=np.uint32),
                   state['position'], state['has_gauss'], state['cached_gaussian']))
    covariance_p = np.asarray(config['covariance_p'], dtype=np.float64)
    covariance_q = np.asarray(config['covariance_q'], dtype=np.float64)
    dimension, size, a = config['dim'], config['n_test'], config['a']
    out = []
    while len(out) < size:
        batch_size = max(config['sampling_batch_factor'] * (size - len(out)), 1024)
        points = rng.multivariate_normal(np.zeros(dimension, dtype=np.float64), covariance_p, size=batch_size)
        valid = np.max(np.abs(points), axis=1) <= a
        out.extend(points[valid].tolist())
    x_test = np.asarray(out[:size], dtype=np.float32)
    z = np.asarray(x_test, dtype=np.float64)
    log_q = multivariate_normal(mean=np.zeros(dimension), cov=covariance_q).logpdf(z)
    log_p = multivariate_normal(mean=np.zeros(dimension), cov=covariance_p).logpdf(z)
    target = (log_q - log_p + checkpoint['normalization']['log_trunc_const']).astype(np.float32)
    for key, value in (('x', x_test), ('target', target)):
        if array_sha256(value) != checkpoint['data_hashes']['test'][key]:
            raise ValueError('Replayed test data differ from the saved record; check code and versions.')
    return x_test, target


# ============================================================
# 12. Single Replication
# ============================================================

def run_one_replication(n: int, s: int, output_dir=BASE_DIR) -> Tuple[int, float, float, float, float, float]:
    seed = 20260411 + 1000 * s + n
    setup_seed(seed)

    # Training set
    x_p_train = sample_truncated_gaussian(n=n, cov=SIGMA_P, a=A)
    x_q_train = sample_truncated_gaussian(n=n, cov=SIGMA_Q, a=A)

    # Independent test set
    test_rng_state = pack_numpy_rng_state()
    x_test = sample_truncated_gaussian(n=N_TEST, cov=SIGMA_P, a=A)
    d_star_test = true_log_density_ratio_tn(x_test)

    # Train the model
    model, lr_init, init_empirical_loss,  epoch_empirical_losses = train_one_model(
        x_p_train=x_p_train,
        x_q_train=x_q_train,
        seed=seed
    )

    # Keep the original process diagnostics, but do not label them final-model error.
    avg_process_error, relative_train_improvement = compute_relative_training_improvement(
        init_empirical_loss=init_empirical_loss,
        epoch_empirical_losses=epoch_empirical_losses
    )

    # Evaluate estimation accuracy on the P training sample only. Reuse the
    # test MSE routine so both errors have the same sample-mean definition.
    d_star_train_p = true_log_density_ratio_tn(x_p_train)
    train_error = compute_full_test_mse(model, x_p_train, d_star_train_p)

    # Keep the final optimization objective separately from estimation MSE.
    train_loss = compute_final_training_error(model, x_p_train, x_q_train)

    # Test error: overall MSE on the full test set
    test_error = compute_full_test_mse(
        model=model,
        x_test=x_test,
        d_star_test=d_star_test
    )

    # Lipschitz constant: computed only for the final trained model
    lipschitz_const = compute_model_lipschitz_constant(model)

    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    path = checkpoint_path(output_dir, n, s)
    metadata = {
        'format_version': 1, 'experiment': 'BDD', 'n': n, 's': s, 'run_seed': seed,
        'model_source': 'final_epoch', 'selected_epoch': EPOCHS, 'epoch_numbering': '1-based',
        'model_config': {'input_dim': DIM, 'width_vec': list(WIDTH_VEC)},
        'model_state_sha256': model_state_sha256(state), 'checkpoint_file': path.name,
        'data_config': {'d0': D0, 'dim': DIM, 'rho': RHO, 'a': A, 'n_test': N_TEST,
                        'covariance_p': SIGMA_P.tolist(), 'covariance_q': SIGMA_Q.tolist(),
                        'sampling_batch_factor': 2},
        'data_hashes': {'train_p': array_sha256(x_p_train), 'train_q': array_sha256(x_q_train),
                        'train_p_target': array_sha256(d_star_train_p),
                        'test': {'x': array_sha256(x_test), 'target': array_sha256(d_star_test)}},
        'test_rng_state': test_rng_state,
        'normalization': {'method': 'original Monte Carlo', 'samples': MC_TRUNC_SAMPLES,
                          'seed_p': 20260411, 'seed_q': 20260412,
                          'log_trunc_p': LOG_TRUNC_P, 'log_trunc_q': LOG_TRUNC_Q,
                          'log_trunc_const': LOG_TRUNC_CONST},
        'training_config': {'epochs': EPOCHS, 'batch_size': 64, 'initial_lr': lr_init,
                            'base_n': BASE_N, 'base_lr': BASE_LR, 'lr_alpha': LR_ALPHA,
                            'minimum_lr': MIN_LR, 'weight_decay': WEIGHT_DECAY,
                            'cosine_min_lr_ratio': COSINE_MIN_LR_RATIO,
                            'shuffle_seed_p': seed + 1, 'shuffle_seed_q': seed + 2,
                            'optimizer': 'original torch.optim.Adam defaults'},
        'metrics': {'train_error': train_error, 'test_error': test_error, 'lipschitz': lipschitz_const,
                    'train_loss': train_loss},
        'train_error_definition': 'MSE on the P training sample against the corrected log-density ratio, final model',
        'train_error_aggregation': 'equal weight for every P training observation',
        'train_loss_definition': 'mean_P softplus(d_hat) + mean_Q softplus(-d_hat), final model',
        'evaluation_target_note': 'training and test targets share the original fixed Monte Carlo truncation correction',
        'test_error_definition': 'original MSE under P against the corrected log-density ratio',
        'legacy_training_diagnostics': {'initial_empirical_loss': init_empirical_loss,
                                        'epoch_empirical_losses': epoch_empirical_losses,
                                        'average_process_error': avg_process_error,
                                        'relative_training_improvement': relative_train_improvement},
        'spectral_formula': 'product of Linear-layer spectral norms; ReLU factors are one',
        'spectral_scope': 'global Euclidean upper bound for the log-density-ratio network output',
        'spectral_arithmetic': 'original torch.linalg.matrix_norm(ord=2)',
        'environment': runtime_info(DEVICE), 'script_sha256': file_sha256(__file__),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state, **metadata}, path)
    path.with_suffix('.json').write_text(json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8')
    return n, train_error, avg_process_error, init_empirical_loss, test_error, lipschitz_const


# ============================================================
# 13. Save Results
# ============================================================

def save_result_row(
    n: int,
    s: int,
    train_error: float,
    avg_process_error: float,
    init_empirical_loss: float,
    test_error: float,
    lipschitz_const: float,
    output_dir=BASE_DIR,
) -> None:
    perf_dir = Path(output_dir) / 'perf'
    perf_dir.mkdir(parents=True, exist_ok=True)
    out_path = perf_dir / f'n{n}s{s}.csv'
    df = pd.DataFrame([{
        "sample_size": n,
        "train_error": train_error,
        "test_error": test_error,
        "lipschitz": lipschitz_const,
    }])
    df.to_csv(out_path, index=False, header=True)


# ============================================================
# 14. Main Program
# ============================================================

def main():
    global EPOCHS, N_TEST, DEVICE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', type=int, nargs='+', default=list(CAND_N))
    parser.add_argument('--s', type=int, nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=N_REPEATS)
    parser.add_argument('--epochs', type=int, default=EPOCHS)
    parser.add_argument('--n-test', type=int, default=N_TEST)
    parser.add_argument('--device', default=str(DEVICE))
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError('At least one training epoch is required.')
    EPOCHS, N_TEST, DEVICE = args.epochs, args.n_test, torch.device(args.device)
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    print(f"Using device: {DEVICE}")
    print("Start experiments for Model (TN) ...")

    for n in args.n:
        print(f"\n===== Sample size n = {n} =====")
        for s in repetitions:

            n_out, train_error, avg_process_error, init_empirical_loss, test_error, lipschitz_const = run_one_replication(n=n, s=s, output_dir=args.output_dir)
            save_result_row(
                n=n_out,
                s=s,
                train_error=train_error,
                avg_process_error=avg_process_error,
                init_empirical_loss=init_empirical_loss,
                test_error=test_error,
                lipschitz_const=lipschitz_const,
                output_dir=args.output_dir,
            )

            print(
                f"n={n}, s{s} | "
                f"train_error={train_error:.6f}, "
                f"test_error={test_error:.6f}, "
                f"Lipschitz Upper Bound={lipschitz_const:.6f}"
            )

    print("\nAll experiments finished.")


if __name__ == "__main__":
    main()
