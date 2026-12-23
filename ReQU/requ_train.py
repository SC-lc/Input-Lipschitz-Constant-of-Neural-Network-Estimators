"""Train ReQU models and evaluate only their final-epoch states."""
import os
# Set this before CUDA initialization to support deterministic matrix operations.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import hashlib
import json
import platform
from pathlib import Path
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from torch.utils.data import DataLoader, TensorDataset
import random

# Set the random seed to ensure reproducibility
def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(42)

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Create directories only when saving; both scripts share this path convention.
BASE_DIR = Path(__file__).resolve().parent
results_dir = BASE_DIR / 'perf'
checkpoints_dir = BASE_DIR / 'checkpoints'
TEST_GRID_SIZE = 500


def model_state_sha256(state_dict):
    """Hash parameter names, dtypes, shapes, and original tensor values."""
    digest = hashlib.sha256()
    for name in sorted(state_dict):
        tensor = state_dict[name].detach().cpu().contiguous()
        descriptor = f"{name}|{tensor.dtype}|{tuple(tensor.shape)}\n"
        digest.update(descriptor.encode('utf-8'))
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def runtime_info():
    """Record the software and device configuration needed for reproduction."""
    return {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'torch': str(torch.__version__),
        'numpy': str(np.__version__),
        'cuda': torch.version.cuda,
        'cudnn': torch.backends.cudnn.version(),
        'device': str(device),
        'device_name': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'torch_threads': torch.get_num_threads(),
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
        'tf32': False,
    }


def save_final_checkpoint(model, sample_size, n_repeat, seed, epochs, base_lr,
                          train_error, test_error, lipschitz):
    """Save the exact final state used for the reported errors and upper bound."""
    checkpoint_dir = Path(checkpoints_dir)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    path = checkpoint_dir / f'n{sample_size}s{n_repeat}_final.pt'
    state = {name: value.detach().cpu().clone()
             for name, value in model.state_dict().items()}
    metadata = {
        'format_version': 1,
        'model_source': 'final_epoch',
        'sample_size': int(sample_size),
        'repeat': int(n_repeat),
        'seed': int(seed),
        'epochs': int(epochs),
        'base_lr': float(base_lr),
        'batch_size': min(256, int(sample_size)),
        'optimizer': 'Adam',
        'adam_betas': [0.9, 0.999],
        'adam_eps': 1e-8,
        'adam_weight_decay': 0.0,
        'data_loader_workers': 0,
        'training_dtype': 'float32',
        'data_generation': 'uniform on [0,1]^2 with noiseless target values',
        'target_function': 'sin(x1**2 * x2)',
        'learning_rate_schedule': 'sample_size_adaptive_cosine_min_1e-5',
        'gradient_clip_norm': 1.0,
        'parameter_clip': [-1.0, 1.0],
        'model_config': {
            'input_dim': model.fc1.in_features,
            'hidden_width': model.fc1.out_features,
            'output_dim': model.fc4.out_features,
        },
        'input_domain': [[0.0, 1.0], [0.0, 1.0]],
        'test_grid_size': int(TEST_GRID_SIZE),
        'checkpoint_file': path.name,
        'model_state_sha256': model_state_sha256(state),
        'metrics': {
            'train_error': float(train_error),
            'test_error': float(test_error),
            'lipschitz_upper': float(lipschitz),
        },
        'environment': runtime_info(),
        'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    }
    torch.save({'model_state_dict': state, **metadata}, path)
    print(f"Final checkpoint saved: {path}; model hash: {metadata['model_state_sha256'][:16]}")
    return metadata


# ==================== 1. Definition of the ReQU Activation Function ====================
class ReQU(nn.Module):
    """Rectified Quadratic Unit (ReQU): (x)_+^2"""

    def forward(self, x):
        return torch.relu(x) ** 2

# ==================== 2. Construction of the Weight-Clipped Neural Network ====================
class ReQUNet(nn.Module):
    def __init__(self, input_dim=2, hidden_width=16, output_dim=1):
        super(ReQUNet, self).__init__()

        # Network architecture: input layer -> hidden layer 1 -> hidden layer 2 -> hidden layer 3 -> output layer
        self.fc1 = nn.Linear(input_dim, hidden_width)
        self.fc2 = nn.Linear(hidden_width, hidden_width)
        self.fc3 = nn.Linear(hidden_width, hidden_width)
        self.fc4 = nn.Linear(hidden_width, output_dim)

        # Activation function
        self.requ = ReQU()

        # Initialize the weights and biases
        self._initialize_weights()

        # Move the model to the designated device
        self.to(device)

    def _initialize_weights(self):
        """Initialize the weights and biases to ensure the value in [-1, 1]"""
        for layer in [self.fc1, self.fc2, self.fc3, self.fc4]:
            nn.init.xavier_uniform_(layer.weight)
            nn.init.zeros_(layer.bias)

            # Clip the weights to [-1, 1]
            with torch.no_grad():
                layer.weight.data = torch.clamp(layer.weight, -1, 1)
                layer.bias.data = torch.clamp(layer.bias, -1, 1)

    def clip_weights(self):
        """Clip the weights to [-1, 1] during training"""
        with torch.no_grad():
            for layer in [self.fc1, self.fc2, self.fc3, self.fc4]:
                layer.weight.data = torch.clamp(layer.weight, -1, 1)
                layer.bias.data = torch.clamp(layer.bias, -1, 1)

    def forward(self, x):
        x = self.fc1(x)
        x = self.requ(x)
        x = self.fc2(x)
        x = self.requ(x)
        x = self.fc3(x)
        x = self.requ(x)
        x = self.fc4(x)
        return x

    @torch.no_grad()
    def compute_lipschitz(self):
        """Compute a Euclidean Lipschitz upper bound on [0, 1]^input_dim.

        B = (rho_1 * rho_2 * rho_3) * product(||W_l||_2, l=1,...,4),
        where rho_l = 2 * max_j max(z_upper[l, j], 0).
        The interval bounds cover the entire input box, not sampled points.
        """
        # Use CPU float64 without changing the trained parameters or their dtype.
        lower = torch.zeros(self.fc1.in_features, dtype=torch.float64, device="cpu")
        upper = torch.ones_like(lower)
        bound = 1.0

        for layer in (self.fc1, self.fc2, self.fc3):
            W = layer.weight.detach().to(device="cpu", dtype=torch.float64)
            b = layer.bias.detach().to(device="cpu", dtype=torch.float64)

            W_pos = W.clamp_min(0)
            W_neg = W.clamp_max(0)

            # Affine interval propagation must include biases.
            z_lower = W_pos @ lower + W_neg @ upper + b
            z_upper = W_pos @ upper + W_neg @ lower + b

            spectral_norm = torch.linalg.svdvals(W)[0].item()
            # ReQU'(z) = 2 * max(z, 0); use the range of this hidden layer.
            rho = 2.0 * z_upper.clamp_min(0).max().item()
            bound *= spectral_norm * rho

            # ReQU is monotone, so its interval endpoints propagate directly.
            lower = z_lower.clamp_min(0).square()
            upper = z_upper.clamp_min(0).square()

        # The output layer is linear; its bias cancels in output differences.
        W_out = self.fc4.weight.detach().to(device="cpu", dtype=torch.float64)
        bound *= torch.linalg.svdvals(W_out)[0].item()

        return float(bound)


# ==================== 3. Target Function ====================
def target_function(x):
    """f(x1, x2) = sin(x1^2 * x2)"""
    return torch.sin(x[:, 0:1] ** 2 * x[:, 1:2])


# ==================== 4. Generation of Training and Test Data ====================
def generate_training_data(n_samples):
    """Generate a prescribed number of training samples from a uniform distribution"""
    points = torch.rand(n_samples, 2, device=device)
    values = target_function(points)
    return points, values

def generate_test_data(grid_size=500):
    """Generate a fixed grid of points as the test set"""
    x = np.linspace(0, 1, grid_size)
    y = np.linspace(0, 1, grid_size)
    xx, yy = np.meshgrid(x, y)
    points = np.stack([xx.ravel(), yy.ravel()], axis=1)
    points = torch.FloatTensor(points).to(device)
    values = target_function(points)
    return points, values


# Generate the fixed test set
test_points, test_values = generate_test_data(grid_size=TEST_GRID_SIZE)


# ==================== 5. Adaptive Learning-Rate Strategy ====================
def get_adaptive_lr(sample_size, base_lr=0.001):
    if sample_size < 500:
        return base_lr * 0.5  
    elif sample_size < 2000:
        return base_lr  
    elif sample_size < 5000:
        return base_lr * 2.0  
    else:
        return base_lr * 3.0 


def get_cosine_annealing_lr(epoch, total_epochs, base_lr, min_lr=1e-5):
    """
    Cosine-annealing learning-rate schedule.
    Ensure that the learning rate decreases smoothly during training.
    """
    cos_inner = np.pi * epoch / total_epochs
    return min_lr + 0.5 * (base_lr - min_lr) * (1 + np.cos(cos_inner))


# ==================== 6. Training Model ====================
def train_model(model, train_loader, sample_size, epochs=200, base_lr=0.001):
    """Optimize for all epochs and return the final state, without model selection.

    Minibatch losses drive optimization only. Reported training/test errors
    are evaluated separately after this function finishes.
    """
    adaptive_base_lr = get_adaptive_lr(sample_size, base_lr)

    optimizer = optim.Adam(model.parameters(), lr=adaptive_base_lr)
    criterion = nn.MSELoss()

    for epoch in range(epochs):
        # Compute the cosine-annealed learning rate for the current epoch
        current_lr = get_cosine_annealing_lr(epoch, epochs, adaptive_base_lr)

        # Update the optimizer learning rate
        for param_group in optimizer.param_groups:
            param_group['lr'] = current_lr

        model.train()

        for batch_x, batch_y in train_loader:
            optimizer.zero_grad()
            output = model(batch_x)
            loss = criterion(output, batch_y)
            loss.backward()

            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)

            optimizer.step()

            # After each optimization step, clip the weights to [-1, 1]
            model.clip_weights()

    return model


# ==================== 7. Evaluation ====================
def evaluate_model(model, data_loader, criterion):
    model.eval()
    total_loss = 0.0
    total_samples = 0

    with torch.no_grad():
        for batch_x, batch_y in data_loader:
            output = model(batch_x)
            batch_size = batch_x.size(0)

            batch_loss = criterion(output, batch_y).item()
            total_loss += batch_loss * batch_size
            total_samples += batch_size

    return total_loss / total_samples


# ==================== 8. Experiment at a Single Sample Size ====================
def run_experiment_for_sample_size(sample_size, n_repeat, epochs=200, base_lr=0.001):
    """Train once, then evaluate and save exactly the final-epoch model."""
    print(f"\n--- Experiment: sample size = {sample_size}, replication = {n_repeat} ---")

    seed = 42 + n_repeat + sample_size * 10
    set_seed(seed)

    # Generate the training data
    train_points, train_values = generate_training_data(sample_size)
    train_dataset = TensorDataset(train_points, train_values)
    g = torch.Generator(device='cpu')
    g.manual_seed(seed)
    train_loader = DataLoader(
        train_dataset, batch_size=min(256, sample_size), shuffle=True,
        generator=g, num_workers=0
    )
    train_eval_loader = DataLoader(
        train_dataset,
        batch_size=min(256, sample_size),
        shuffle=False,
        num_workers=0
    )

    test_dataset = TensorDataset(test_points, test_values)
    test_loader = DataLoader(
        test_dataset,
        batch_size=1024,
        shuffle=False,
        num_workers=0
    )

    # Instantiate a new model
    model = ReQUNet(input_dim=2, hidden_width=16, output_dim=1)

    model = train_model(model, train_loader, sample_size, epochs=epochs, base_lr=base_lr)

    criterion = nn.MSELoss()

    train_error = evaluate_model(model, train_eval_loader, criterion)
    test_error = evaluate_model(model, test_loader, criterion)
    lipschitz = model.compute_lipschitz()

    print(f"\n  Final training MSE: {train_error: .18f}, "
          f"Final test MSE: {test_error: .18f}, "
          f"Lipschitz upper bound on [0,1]^2: {lipschitz:.6f}")

    # Save the same final state used above; no additional fitting is performed.
    metadata = save_final_checkpoint(
        model, sample_size, n_repeat, seed, epochs, base_lr,
        train_error, test_error, lipschitz
    )
    save_results_to_csv(
        train_error, test_error, lipschitz, sample_size, n_repeat, metadata=metadata
    )

    return train_error, test_error, lipschitz

# ==================== 9. Result Aggregation ====================
def save_results_to_csv(train_error, test_error, lipschitz, sample_size, n_repeat,
                        metadata=None):
    """Save final training MSE, final test MSE, and the domain-specific bound."""
    filename = f"n{sample_size}s{n_repeat}.csv"
    os.makedirs(results_dir, exist_ok=True)
    filepath = os.path.join(results_dir, filename)

    # Preserve the three-column format for downstream aggregation.
    result_matrix = np.array([[train_error, test_error, lipschitz]])
    np.savetxt(filepath, result_matrix, delimiter=',', fmt='%.18f')
    if metadata is not None:
        Path(filepath).with_suffix('.json').write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2, sort_keys=True),
            encoding='utf-8'
        )

    print(f"Results have been saved to: {filepath}")


# ==================== 10. Main Experiment ====================
def main():
    # Training sample sizes
    sample_sizes = [100, 141, 200, 284, 403, 572, 812, 1153, 1637, 2325, 3302, 4690, 6660, 9461, 10000]

    # Number of repeated experiments for each sample size
    n_repeats = 50

    epochs = 200
    all_summary_data = []

    for sample_size in sample_sizes:
        for repeat in range(1, n_repeats+1):
            train_error, test_error, lipschitz = run_experiment_for_sample_size(
                sample_size, repeat, epochs
            )

            # Record the summary statistics
            all_summary_data.append({
                'sample_size': sample_size,
                'repeat': repeat,
                'train_error': train_error,
                'test_error': test_error,
                'lipschitz': lipschitz
            })

    return all_summary_data


if __name__ == "__main__":
    all_results = main()

    print("\n" + "=" * 60)
    print("All experiments have been completed!")
    print("=" * 60)
    print(f"Result files are stored in: {os.path.abspath(results_dir)}/")
