"""Train DFR on GPU when available and save its validation-best state."""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import argparse
import hashlib
import inspect
import json
from pathlib import Path
import platform
import pickle
import sys
import random
import numpy as np
import pandas as pd
import scipy
import sklearn
from scipy.linalg import svd
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset


BASE_DIR = Path(__file__).resolve().parent
SAMPLE_SIZES = (100, 118, 139, 164, 193, 228, 268, 316, 373, 439, 518, 611, 720, 849, 1000)
CONTINUOUS_INDICES = (0, 1, 2, 3, 4, 5)
BINARY_INDICES = (6, 7, 8)
BOUNDED_INDICES = (0, 1, 2)
LOWER_BOUNDS = (-1.0, 0.0, 1.0)
UPPER_BOUNDS = (0.0, 1.0, 2.0)



# ==================== Global random-seed configuration ====================
def set_global_seed(seed):
    """Set global random seeds to make repeated experiments as reproducible as possible"""
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    torch.use_deterministic_algorithms(True)


def resolve_device(value='auto'):
    """Prefer CUDA automatically, but fail clearly for an unavailable explicit GPU."""
    if str(value) == 'auto':
        value = 'cuda' if torch.cuda.is_available() else 'cpu'
    device = torch.device(value)
    if device.type == 'cuda':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable. Install CUDA-enabled PyTorch or use --device cpu.')
        if device.index is None:
            device = torch.device('cuda', torch.cuda.current_device())
    return device


# ==================== 1. Original batch-dependent residual network ====================
class Norm(nn.Module):
    """Preserve NN_class.Norm, including its live eval-mode batch statistics."""
    def __init__(self, d, axis=-2, eps=1e-6):
        super().__init__()
        self.d = d
        self.axis = axis
        self.eps = eps
        self.alpha = nn.Parameter(torch.randn(d))
        self.bias = nn.Parameter(torch.randn(d))

    def forward(self, x):
        dim_size = x.shape[self.axis]
        if dim_size > 1:
            avg = x.mean(axis=self.axis, keepdim=True)
            std = x.std(axis=self.axis, unbiased=False, keepdim=True)
            std = std + self.eps
        else:
            avg = x
            std = torch.full_like(x, self.eps)
        norm = self.alpha * (x - avg) / std + self.bias
        return norm


class _InlineMLP(nn.Module):
    """Fallback preserving the parameter order and forward operations of NN_class.MLP."""
    def __init__(self, num_features, num_response, number_layer=4, hidden=64, dropout=0.3):
        super().__init__()
        self.hidden = hidden
        self.layer = number_layer - 1
        self.linear_1 = nn.Linear(num_features, hidden)
        self.linear_hidden = nn.ModuleList([nn.Linear(hidden, hidden) for _ in range(self.layer)])
        self.linear_out = nn.Linear(hidden, num_response)
        self.norm1 = Norm(hidden, axis=-2)
        self.linear_bn = nn.ModuleList([Norm(hidden, axis=-2) for _ in range(self.layer)])
        self.drop = nn.ModuleList([nn.Dropout(dropout) for _ in range(self.layer)])

    def forward(self, x):
        x_ = F.relu(self.norm1(self.linear_1(x)))
        for i in range(self.layer):
            x_ = x_ + F.relu(self.linear_bn[i](self.linear_hidden[i](self.drop[i](x_))))
        x_ = self.linear_out(x_)
        return x_


# Prefer the supplied implementation. An error inside an existing module is
# propagated, so a broken dependency does not silently select another model.
try:
    import NN_class as _nn_class
except ModuleNotFoundError as error:
    if error.name != 'NN_class':
        raise
    _nn_class = None

if _nn_class is not None and hasattr(_nn_class, 'MLP'):
    _MLPBase = _nn_class.MLP
    MODEL_IMPLEMENTATION = 'NN_class.MLP'
    MODEL_SOURCE_FILE = Path(_nn_class.__file__).resolve()
else:
    _MLPBase = _InlineMLP
    MODEL_IMPLEMENTATION = 'inline MLP'
    MODEL_SOURCE_FILE = Path(__file__).resolve()


class MLP(_MLPBase):
    """Add the corrected bound without overriding initialization or forward."""

    @torch.no_grad()
    def compute_lipschitz_constant(self):
        """Bound the original batch map, including normalization and residuals."""
        if self.training:
            raise ValueError('Compute the prediction bound in eval mode, with dropout disabled.')
        linears = (self.linear_1, *self.linear_hidden, self.linear_out)
        weight_norms = [float(svd(layer.weight.detach().cpu().double().numpy(),
                                  full_matrices=False, compute_uv=False)[0]) for layer in linears]
        normalization = (self.norm1, *self.linear_bn)
        factors = [float(layer.alpha.detach().cpu().double().abs().max()) / layer.eps
                   for layer in normalization]
        residual_factors = [1.0 + factor * weight_norm
                            for factor, weight_norm in zip(factors[1:], weight_norms[1:-1])]
        bound = factors[0] * weight_norms[0]
        for factor in residual_factors:
            bound *= factor
        bound *= weight_norms[-1]
        self.spectral_bound_record = {
            'upper_bound': float(bound), 'linear_spectral_norms': weight_norms,
            'normalization_factors': factors, 'normalization_eps': [layer.eps for layer in normalization],
            'residual_factors': residual_factors,
            'formula': '||W_out||_2 * K_0 * ||W_1||_2 * product_i(1+K_i*||W_hidden_i||_2)',
            'normalization_formula': 'K_i=||alpha_i||_infinity/eps_i for std+eps normalization',
            'scope': 'fixed-size batch map with Frobenius input/output norms; also bounds each g_{B,i}',
            'arithmetic': 'CPU float64 SVD; no directed interval rounding',
        }
        return float(bound)


# ==================== 2. DNN regression training routine  ====================
def DNN_regression(x, y, xout, layer=4, hidden=64, dropout=0.3, lr=0.0005,
                   num_epochs=2000, seed=None, device='auto'):
    """Train on the selected device while preserving the original sample order."""
    device = resolve_device(device)

    if seed is not None:
        try:
            seed = int(seed)
            random.seed(seed)
        except (ValueError, TypeError):
            print(f"Warning: invalid seed value ({seed}). Proceeding without resetting the random seed.")
            seed = None

    layer = int(layer)
    hidden = int(hidden)
    num_epochs = int(num_epochs)

    x = torch.tensor(np.array(x).astype(np.float32)).to(device)
    y = torch.tensor(np.array(y).astype(np.float32)).to(device)
    xout = torch.tensor(np.array(xout).astype(np.float32)).to(device)

    # Retrieve the input and output dimensions
    n, p = x.shape
    dim_res = y.shape[1]

    # Split the data into training and validation subsets
    n_train = int(n * 0.8)
    x_train = x[:n_train, ]
    x_valid = x[n_train:, ]
    y_train = y[:n_train, ]
    y_valid = y[n_train:, ]

    # The loader has the original length, generator and sampler. It yields CPU
    # indices instead of copying feature/target rows from CPU every mini-batch.
    train_ds = TensorDataset(torch.arange(n_train, dtype=torch.long, device='cpu'))
    generator = torch.Generator()
    if seed is not None:
        generator.manual_seed(seed)
    train_dl = DataLoader(train_ds, batch_size=30, shuffle=True, generator=generator, num_workers=0)

    # Initialize the model, optimizer, and loss function
    model = MLP(num_features=p, num_response=dim_res, number_layer=layer,
                hidden=hidden, dropout=dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    loss = nn.MSELoss()

    # Initialize variables
    min_valid_loss = float("inf")
    err_valid = []
    min_epoch = 0
    best_model_state = None

    for epoch in range(num_epochs):
        model = model.train()
        # This is the same DataLoader-generated order and the same final short
        # batch. Its independent CPU generator does not consume dropout RNG.
        epoch_order = torch.cat([batch[0] for batch in train_dl]).to(device)
        for start in range(0, n_train, 30):
            indices = epoch_order[start:start + 30]
            x_obs = x_train.index_select(0, indices)
            y_obs = y_train.index_select(0, indices)
            # Forward propagation
            y_pred = model(x_obs)
            cost = loss(y_pred, y_obs)

            # Backpropagation and parameter update
            optimizer.zero_grad()
            cost.backward()
            optimizer.step()

        # Validation step
        model = model.eval()
        with torch.no_grad():
            y_pred = model(x_valid)
            cost = loss(y_pred, y_valid)
            err_valid.append(cost.item())

            # Save the current model if the validation loss improves
            if min_valid_loss > err_valid[epoch]:
                min_valid_loss = err_valid[epoch]
                # Keep the snapshot on the active device; copy to CPU when saving.
                best_model_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
                min_epoch = epoch

        if epoch == 0 or (epoch + 1) % 50 == 0 or epoch + 1 == num_epochs:
            print(f'Epoch {epoch + 1}/{num_epochs}: validation={err_valid[-1]:.6g}; '
                  f'best={min_valid_loss:.6g} at epoch {min_epoch + 1}', flush=True)

        # Early stopping
        if min_epoch + 500 < epoch:
            break

    # Keep the original model reconstruction, including its RNG consumption.
    if best_model_state is None:
        raise RuntimeError('Training produced no finite validation-best model.')
    best_model = MLP(p, dim_res, layer, hidden, dropout).to(device)
    best_model.load_state_dict(best_model_state)
    best_model.eval()
    best_model.fit_record = {
        'selected_epoch': min_epoch + 1, 'epochs_run': epoch + 1,
        'best_validation_loss': float(min_valid_loss), 'validation_losses': err_valid,
        'selection_rule': 'strictly smallest validation loss; first epoch on exact ties',
        'early_stopping_rule': 'original zero-based min_epoch + 500 < epoch',
        'model_config': {'num_features': p, 'num_response': dim_res, 'number_layer': layer,
                         'hidden': hidden, 'dropout': dropout},
        'training_config': {'learning_rate': lr, 'batch_size': 30, 'epochs_requested': num_epochs,
                            'optimizer': 'Adam', 'device': str(device), 'loader_seed': seed,
                            'shuffle': 'original CPU DataLoader order, one index transfer per epoch'},
    }

    # 1. Re-evaluate the best validation model on the training subset
    with torch.no_grad():
        y_pred_train = best_model(x_train)
        train_error = loss(y_pred_train, y_train).item()

    # 2. Generate predictions for `xout` using the best validation model
    with torch.no_grad():
        y_pred = best_model(xout)

    # Return the results and the model
    return y_pred.detach().cpu().numpy(), best_model, train_error, min_valid_loss


# ==================== 3. Wasserstein distance computation ====================
def wasserstein_distance_1d(dist1, dist2):
    """Compute the one-dimensional second-order Wasserstein distance"""
    return np.sqrt(np.mean((np.sort(dist1) - np.sort(dist2)) ** 2))


def mspe(y_true_list, y_pred_list):
    """Compute the mean squared prediction error under the Wasserstein metric (MSPE)"""
    total_error = 0
    n = len(y_true_list)
    for y_true, y_pred in zip(y_true_list, y_pred_list):
        total_error += wasserstein_distance_1d(y_true, y_pred) ** 2
    return total_error / n


# # ==================== 4. Data generator ====================
def generate_data(n, N=100, p=9, seed=None):
    """Generate synthetic data for the simulation study"""
    if seed is not None:
        np.random.seed(seed)

    x = np.zeros((n, p))
    x[:, 0] = np.random.uniform(-1, 0, n)
    x[:, 1] = np.random.uniform(0, 1, n)
    x[:, 2] = np.random.uniform(1, 2, n)
    x[:, 3] = np.random.normal(0, 1, n)
    x[:, 4] = np.random.normal(-10, 3, n)
    x[:, 5] = np.random.normal(10, 3, n)
    x[:, 6] = np.random.binomial(1, 0.6, n)
    x[:, 7] = np.random.binomial(1, 0.7, n)
    x[:, 8] = np.random.binomial(1, 0.3, n)

    y = []
    y_true_params = []

    for i in range(n):
        expect_eta = 3 * (np.sin(np.pi * x[i, 0]) + np.cos(np.pi * x[i, 1])) * x[i, 7] + \
                     (5 * x[i, 3] ** 2 + x[i, 4]) * x[i, 6]

        expect_sigma = 3 + 0.5 * (np.sin(np.pi * x[i, 0]) + np.cos(np.pi * x[i, 1])) * x[i, 7] + \
                       np.abs(5 * x[i, 3] ** 2 + x[i, 4]) * x[i, 6]

        mu = np.random.normal(expect_eta, 0.5)
        sigma = np.random.gamma(expect_sigma ** 2, 1 / expect_sigma)

        samples = mu + sigma * np.random.randn(N)
        y.append(np.sort(samples))
        y_true_params.append([mu, sigma])

    return x, y, np.array(y_true_params)


# ==================== 5. Manifold learning ====================
def pairwise_wasserstein_distances(y_train):
    """Batch each matrix row using the original elementwise distance formula."""
    samples = np.sort(np.asarray(y_train), axis=1)
    n = len(samples)
    distances = np.zeros((n, n))
    for i in range(n - 1):
        differences = samples[i] - samples[i + 1:]
        values = np.sqrt(np.mean(differences ** 2, axis=1))
        distances[i, i + 1:] = values
        distances[i + 1:, i] = values
    return distances


def compute_manifold_embedding(y_train, r=2):
    """Compute a low-dimensional manifold embedding for the training distributions"""
    from scipy.sparse.csgraph import shortest_path
    from sklearn.manifold import MDS

    n = len(y_train)

    # Retain the original formula, but remove per-pair Python calls and sorts.
    dist_matrix = pairwise_wasserstein_distances(y_train)

    # Following the ISOMAP idea, construct a k-nearest-neighbor graph
    k = min(10, n // 5)
    knn_graph = np.zeros_like(dist_matrix)
    for i in range(n):
        indices = np.argsort(dist_matrix[i])[1:k + 1]
        knn_graph[i, indices] = dist_matrix[i, indices]
        knn_graph[indices, i] = dist_matrix[indices, i]

    # Compute shortest-path (geodesic) distances on the graph
    geodesic_dist = shortest_path(knn_graph, directed=False)

    # Apply multidimensional scaling (MDS) for dimensionality reduction
    mds = MDS(n_components=r, metric='precomputed', random_state=42)
    embedding = mds.fit_transform(geodesic_dist)

    return embedding


# ==================== 6. Local Frechet regression ====================
def local_frechet_regression(Z_train, Y_train, Z_pred, bw=0.1, N_samples=100):
    """A simplified local Frechet regression routine with a fixed output sample size `N_samples`"""
    n_train = len(Y_train)
    n_pred = Z_pred.shape[0]
    Y_pred = []

    for i in range(n_pred):
        # Compute Euclidean distances in the latent space
        distances = np.linalg.norm(Z_train - Z_pred[i:i + 1], axis=1)

        if bw <= 0:
            bw = 0.1

        weights = np.exp(-distances ** 2 / (2 * bw ** 2))

        if np.sum(weights) == 0:
            weights = np.ones(n_train) / n_train
        else:
            weights = weights / np.sum(weights)

        weights = np.nan_to_num(weights, nan=1.0 / n_train)

        output_samples = []
        total_samples_needed = N_samples

        for j in range(n_train):
            n_from_j = int(weights[j] * total_samples_needed + 0.5)
            if n_from_j > 0:
                n_available = min(n_from_j, len(Y_train[j]))
                if n_available > 0:
                    if n_available <= len(Y_train[j]):
                        output_samples.extend(np.random.choice(Y_train[j], n_available, replace=False))
                    else:
                        output_samples.extend(np.random.choice(Y_train[j], n_available, replace=True))

        while len(output_samples) < total_samples_needed:
            j = np.random.choice(n_train)
            if len(Y_train[j]) > 0:
                output_samples.append(np.random.choice(Y_train[j]))

        output_samples = output_samples[:total_samples_needed]
        Y_pred.append(np.sort(output_samples))

    return Y_pred


def checkpoint_path(output_dir, n, s):
    return Path(output_dir) / 'checkpoint' / f'n{n}s{s}.pt'


def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_definition_record():
    """Identify the actual source of the model selected by this process."""
    return {'implementation': MODEL_IMPLEMENTATION, 'source_file': MODEL_SOURCE_FILE.name,
            'source_sha256': file_sha256(MODEL_SOURCE_FILE)}


def tensor_sha256(value):
    value = value.detach().cpu().contiguous()
    digest = hashlib.sha256(f'{value.dtype}|{tuple(value.shape)}\n'.encode())
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def array_sha256(value):
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256(f'{value.dtype}|{value.shape}\n'.encode())
    digest.update(value.tobytes())
    return digest.hexdigest()


def model_state_sha256(state):
    digest = hashlib.sha256()
    for name in sorted(state):
        digest.update(name.encode())
        digest.update(tensor_sha256(state[name]).encode())
    return digest.hexdigest()


def runtime_info(eval_device='cpu'):
    eval_device = resolve_device(eval_device)
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': str(np.__version__), 'pandas': str(pd.__version__), 'torch': str(torch.__version__),
        'scipy': str(scipy.__version__), 'scikit_learn': str(sklearn.__version__),
        'cuda': torch.version.cuda, 'device': str(eval_device), 'torch_threads': torch.get_num_threads(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'matmul_allow_tf32': torch.backends.cuda.matmul.allow_tf32,
        'cudnn_allow_tf32': torch.backends.cudnn.allow_tf32,
        'cpu': platform.processor(),
        'cuda_device_name': torch.cuda.get_device_name(eval_device) if eval_device.type == 'cuda' else None,
    }


def get_manifold_embedding(y_train, r=2, cache_dir=None):
    """Reuse only an embedding with matching data, code, settings and environment."""
    if cache_dir is None:
        return compute_manifold_embedding(y_train, r), {'enabled': False, 'hit': False}
    from sklearn.manifold import MDS
    from threadpoolctl import threadpool_info

    algorithm_source = inspect.getsource(pairwise_wasserstein_distances) + inspect.getsource(compute_manifold_embedding)
    identity = {
        'data_sha256': array_sha256(np.asarray(y_train)), 'n': len(y_train), 'r': r,
        'algorithm_sha256': hashlib.sha256(algorithm_source.encode()).hexdigest(),
        'mds_parameters': MDS(n_components=r, metric='precomputed', random_state=42).get_params(),
        'numpy': str(np.__version__), 'scipy': str(scipy.__version__), 'scikit_learn': str(sklearn.__version__),
        'platform': platform.platform(), 'cpu': platform.processor(),
        'thread_pools': [{key: item.get(key) for key in ('internal_api', 'prefix', 'version', 'num_threads')}
                         for item in threadpool_info()],
    }
    identity_text = json.dumps(identity, sort_keys=True)
    key = hashlib.sha256(identity_text.encode()).hexdigest()
    path = Path(cache_dir) / f'{key}.npz'
    if path.exists():
        with np.load(path, allow_pickle=False) as saved:
            embedding = saved['embedding'].copy()
            valid = (str(saved['identity'].item()) == identity_text and
                     embedding.shape == (len(y_train), r) and
                     array_sha256(embedding) == str(saved['sha256'].item()))
        if not valid:
            raise ValueError(f'Embedding-cache verification failed: {path}. Use --no-embedding-cache to recompute.')
        print('Loaded the verified CPU embedding cache.', flush=True)
        return embedding, {'enabled': True, 'hit': True, 'file': path.name, 'key': key}

    embedding = compute_manifold_embedding(y_train, r)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f'.{key}.{os.getpid()}.tmp')
    with temporary.open('wb') as stream:
        np.savez_compressed(stream, embedding=embedding, identity=np.asarray(identity_text),
                            sha256=np.asarray(array_sha256(embedding)))
    temporary.replace(path)
    return embedding, {'enabled': True, 'hit': False, 'file': path.name, 'key': key}


def completed_result(output_dir, n, s, N, r, n_test, num_epochs, device):
    """Return a matching completed row, or None when the experiment must run."""
    path = checkpoint_path(output_dir, n, s)
    performance = Path(output_dir) / 'perf' / f'n{n}s{s}.csv'
    if not all(item.is_file() for item in (path, path.with_suffix('.json'), performance)):
        return None
    try:
        record = json.loads(path.with_suffix('.json').read_text(encoding='utf-8'))
        matches = (
            record.get('experiment') == 'DFR-original-batch-MLP' and
            record.get('model_source') == 'validation_best' and
            (record.get('n'), record.get('s')) == (n, s) and
            record.get('experiment_config') == {'N': N, 'r': r, 'n_test': n_test, 'num_epochs': num_epochs} and
            record.get('script_sha256') == file_sha256(__file__) and
            record.get('model_definition') == model_definition_record() and
            record.get('environment') == runtime_info(device)
        )
        if not matches:
            return None
        saved = torch.load(path, map_location='cpu', weights_only=True)
        if (saved.get('model_state_sha256') != record['model_state_sha256'] or
                model_state_sha256(saved['model_state_dict']) != record['model_state_sha256'] or
                saved.get('metrics') != record['metrics'] or
                any(tensor_sha256(saved[name]) != digest for name, digest in saved['saved_tensor_hashes'].items())):
            return None
        frame = pd.read_csv(performance, float_precision='round_trip')
        if len(frame) != 1 or list(frame.columns) != ['sample_size', 'train_error', 'test_error', 'lipschitz']:
            return None
        if frame.iloc[0]['sample_size'] != n:
            return None
        if any(float(frame.iloc[0][name]) != record['metrics'][name]
               for name in ('train_error', 'test_error', 'lipschitz')):
            return None
        return frame
    except (OSError, ValueError, KeyError, EOFError, RuntimeError, pickle.UnpicklingError):
        # Incomplete files from an interrupted save must not count as a finished run.
        return None


def load_saved_model(path, eval_device='auto'):
    eval_device = resolve_device(eval_device)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['experiment'] != 'DFR-original-batch-MLP' or checkpoint['model_source'] != 'validation_best':
        raise ValueError('Expected a validation-best checkpoint for the original batch-dependent DFR network.')
    if model_state_sha256(checkpoint['model_state_dict']) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    model = MLP(**checkpoint['model_config'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.to(eval_device).eval().requires_grad_(False), checkpoint


def load_test_inputs(checkpoint):
    inputs = checkpoint['test_inputs']
    if tensor_sha256(inputs) != checkpoint['saved_tensor_hashes']['test_inputs']:
        raise ValueError('Saved test-input hash mismatch.')
    return inputs


# ==================== 7. DFR experiment ====================
def run_dfr_experiment(n_samples, N=100, r=2, n_test=100, rep_idx=0, num_epochs=500,
                       output_dir=BASE_DIR, device='auto', cache_embedding=True, skip_completed=False):
    """Run a single DFR experiment and return the resulting performance summary"""

    device = resolve_device(device)
    print(f"Sample size n={n_samples}, replication {rep_idx}; model={MODEL_IMPLEMENTATION}; device={device}", flush=True)


    # Set the random seed for the current replication
    seed = 42 + rep_idx * 100
    set_global_seed(seed)
    if skip_completed:
        result = completed_result(output_dir, n_samples, rep_idx, N, r, n_test, num_epochs, device)
        if result is not None:
            print('Skipped the verified completed experiment.', flush=True)
            return result

    # 1. Generate training and test data
    x_train, y_train, y_true_params_train = generate_data(n_samples, N, seed=seed)
    x_test, y_test, y_true_params_test = generate_data(n_test, N, seed=seed + 1000)

    # 2. Perform manifold learning using the training set only
    print('Computing or loading the CPU manifold embedding...', flush=True)
    cache_dir = Path(output_dir) / 'checkpoint' / 'embedding_cache' if cache_embedding else None
    Z_train, cache_record = get_manifold_embedding(y_train, r=r, cache_dir=cache_dir)

    # Standardize the embedding using training data only
    scaler = StandardScaler()
    Z_train_scaled = scaler.fit_transform(Z_train)

    # Approximate the test-set latent representation using the true underlying parameters
    Z_test_scaled = scaler.transform(y_true_params_test[:, :r])

    # 3. Split the data into training and validation subsets
    n_val = int(0.2 * n_samples)
    x_train_dnn = x_train[:-n_val]
    x_val_dnn = x_train[-n_val:]
    Z_train_dnn = Z_train_scaled[:-n_val]
    Z_val_dnn = Z_train_scaled[-n_val:]

    # 4. Train the DNN via `DNN_regression`
    x_dnn_all = np.vstack([x_train_dnn, x_val_dnn])
    z_dnn_all = np.vstack([Z_train_dnn, Z_val_dnn])

    Z_pred_test, model, train_error, best_val_error = DNN_regression(
        x=x_dnn_all,
        y=z_dnn_all,
        xout=x_test,
        layer=4,
        hidden=64,
        dropout=0.3,
        lr=0.0005,
        num_epochs=num_epochs,
        seed=seed,
        device=device
    )

    Z_test_tensor = torch.tensor(Z_test_scaled, dtype=torch.float32)
    Z_pred_tensor = torch.tensor(Z_pred_test, dtype=torch.float32)
    test_error = nn.MSELoss()(Z_pred_tensor, Z_test_tensor).item()

    lipschitz_const = model.compute_lipschitz_constant()

    # 5. Generate predictions via local Frechet regression
    with torch.no_grad():
        Z_pred_train = model(torch.tensor(x_train, dtype=torch.float32, device=device)).cpu().numpy()
        Z_pred_train = scaler.inverse_transform(Z_pred_train)

        Z_pred_test_inv = scaler.inverse_transform(Z_pred_test)

    Z_range = np.ptp(Z_pred_train, axis=0).mean()
    bw = max(0.1, Z_range * 0.1)

    y_test_pred = local_frechet_regression(Z_pred_train, y_train, Z_pred_test_inv, bw, N_samples=N)

    dfr_mspe_value = mspe(y_test, y_test_pred)

    # Save the same selected model used for every neural-component metric.
    state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    tensors = {
        'train_inputs': torch.tensor(x_dnn_all, dtype=torch.float32),
        'train_targets': torch.tensor(z_dnn_all, dtype=torch.float32),
        'test_inputs': torch.tensor(x_test, dtype=torch.float32),
        'test_targets_proxy': Z_test_tensor.detach().cpu(),
    }
    path = checkpoint_path(output_dir, n_samples, rep_idx)
    metadata = {
        'format_version': 1, 'experiment': 'DFR-original-batch-MLP', 'n': n_samples, 's': rep_idx,
        'model_source': 'validation_best', 'run_seed': seed, 'holder_seed': seed + 777777,
        'selected_epoch': model.fit_record['selected_epoch'], 'epoch_numbering': '1-based',
        'best_validation_loss': float(best_val_error), 'fit_record': model.fit_record,
        'model_config': model.fit_record['model_config'], 'checkpoint_file': path.name,
        'model_definition': model_definition_record(),
        'model_state_sha256': model_state_sha256(state),
        'experiment_config': {'N': N, 'r': r, 'n_test': n_test, 'num_epochs': num_epochs},
        'embedding_cache': cache_record,
        'execution': {'device': str(device), 'initialization_device': 'cpu', 'training_dtype': 'float32',
                      'data_residency': 'entire training, validation and prediction inputs on the selected device',
                      'embedding_device': 'cpu', 'spectral_svd_device': 'cpu',
                      'reproducibility_scope': 'same configuration, device, software and hardware; CPU/CUDA results may differ'},
        'n_train': int(0.8 * n_samples), 'n_validation': n_samples - int(0.8 * n_samples),
        'saved_tensor_hashes': {name: tensor_sha256(value) for name, value in tensors.items()},
        'data_hashes': {'x_train': array_sha256(x_train), 'x_test': array_sha256(x_test),
                        'y_train': array_sha256(np.asarray(y_train)), 'y_test': array_sha256(np.asarray(y_test)),
                        'embedding': array_sha256(Z_train), 'embedding_scaled': array_sha256(Z_train_scaled)},
        'embedding_scaler': {'mean': scaler.mean_.tolist(), 'scale': scaler.scale_.tolist(), 'var': scaler.var_.tolist()},
        'input_domain': {'type': 'mixed', 'continuous_indices': list(CONTINUOUS_INDICES),
                         'binary_indices': list(BINARY_INDICES), 'binary_values': [0.0, 1.0],
                         'bounded_indices': list(BOUNDED_INDICES), 'lower': list(LOWER_BOUNDS),
                         'upper': list(UPPER_BOUNDS), 'unbounded_indices': [3, 4, 5]},
        'prediction_function': 'F(X): entire raw covariate batch -> standardized r-dimensional embeddings',
        'holder_prediction_function': 'g_{B,i}(x)=F(B with row i replaced by x)[i]; B is the saved full test batch',
        'spectral_scope': 'Frobenius bound for each fixed-size batch map; also bounds each conditional g_{B,i}; not the DFR decoder',
        'spectral_formula': model.spectral_bound_record['formula'],
        'spectral_bound_details': model.spectral_bound_record,
        'architecture_reference': 'original supplied NN_class.MLP and NN_class.Norm',
        'architecture_change': 'none; original initialization, normalization, residuals and dropout retained',
        'normalization_behavior': 'live mean/std over the whole evaluation batch, even in eval mode',
        'metric_batch_contexts': {'train_error': 'entire original first-80-percent training subset',
                                  'validation_error': 'entire original validation subset',
                                  'test_error': 'entire saved test batch',
                                  'holder': 'entire saved test batch with one row replaced per probe'},
        'train_error_definition': 'MSE on the original first 80 percent against fitted standardized embedding coordinates',
        'test_error_definition': 'legacy proxy MSE against scaler.transform(true distribution parameters), not aligned test ISOMAP truth',
        'metrics': {'train_error': float(train_error), 'test_error': float(test_error), 'lipschitz': float(lipschitz_const)},
        'legacy_frechet_diagnostic': {'mspe': float(dfr_mspe_value), 'bandwidth': float(bw),
                                      'definition': 'unchanged stochastic local-reconstruction MSPE against empirical test distributions'},
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state, **tensors, **metadata}, path)
    path.with_suffix('.json').write_text(json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8')
    results_df = pd.DataFrame([[n_samples, train_error, test_error, lipschitz_const]],
                              columns=['sample_size', 'train_error', 'test_error', 'lipschitz'])
    perf_dir = Path(output_dir) / 'perf'
    perf_dir.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(perf_dir / f'n{n_samples}s{rep_idx}.csv', index=False)
    print(f'n={n_samples} s={rep_idx}: train_error={train_error:.6g}, '
          f'test_error={test_error:.6g}, spectral_upper_bound={lipschitz_const:.6g}')
    return results_df


def main_experiment():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--n', nargs='+', type=int, default=list(SAMPLE_SIZES))
    parser.add_argument('--s', nargs='+', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=500)
    parser.add_argument('--N', type=int, default=100, help='Observations per distribution, as in the original generator.')
    parser.add_argument('--n-test', type=int, default=100)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    parser.add_argument('--device', default='auto', help='auto prefers CUDA; use cuda, cuda:1, or cpu explicitly.')
    parser.add_argument('--no-embedding-cache', action='store_true', help='Recompute the embedding instead of caching it.')
    parser.add_argument('--skip-completed', action='store_true', help='Skip only complete, matching, verified experiments.')
    args = parser.parse_args()
    if args.epochs < 1 or args.n_test < 1 or args.N < 2 or min(args.n) < 5:
        raise ValueError('Use positive epoch/test counts, N>=2 and n>=5.')
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    device = resolve_device(args.device)
    for n in args.n:
        for s in repetitions:
            run_dfr_experiment(n, N=args.N, r=2, n_test=args.n_test, rep_idx=s,
                               num_epochs=args.epochs, output_dir=args.output_dir, device=device,
                               cache_embedding=not args.no_embedding_cache, skip_completed=args.skip_completed)


if __name__ == '__main__':
    main_experiment()
