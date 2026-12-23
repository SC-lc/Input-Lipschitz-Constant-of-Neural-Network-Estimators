"""Train the original median Q-Network and measure its VALIDATION-BEST model."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import sys
import numpy as np
import os
import torch
import pandas as pd
import torch.nn as nn
import torch.optim as optim
import scipy

from funcs import Sanity, Scenario1, Scenario2, Scenario3, Scenario4, Scenario5
from neural_model import QuantileNetworkModule, device
from utils import batches
from torch_utils import clip_gradient


BASE_DIR = Path(__file__).resolve().parent
SCENARIOS = {'Scenario1': Scenario1, 'Scenario2': Scenario2, 'Scenario4': Scenario4}
SAMPLE_SIZES = [100, 152, 231, 351, 534, 811, 1233, 1874, 2848, 4329, 6579, 10000]


def quantile_loss_np(y_true, y_pred, tau=0.5):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    err = y_true - y_pred
    return np.mean(np.maximum(tau * err, (tau - 1.0) * err))

def empirical_l2_np(y_true, y_pred):
    y_true = np.asarray(y_true).reshape(-1)
    y_pred = np.asarray(y_pred).reshape(-1)
    return np.mean((y_true - y_pred) ** 2)

@torch.no_grad()
def calculate_lipschitz_constant(model):
    """
    Compute a Lipschitz upper bound for the ReLU network.

    The bound is constructed as the product of the spectral norms of the
    layer-wise weight matrices, together with the contribution induced by the
    input standardization and output rescaling.
    """
    if model.n_out != 1 or np.asarray(model.y_std).size != 1:
        raise ValueError('This bound is implemented for the original scalar, single-quantile experiment.')
    model.eval()

    x_stds = np.asarray(model.X_stds).reshape(-1)
    x_stds = np.where(x_stds == 0, 1.0, x_stds)
    total_lip = 1.0 / float(np.min(np.abs(x_stds)))

    for layer in model.fc_in:
        if isinstance(layer, torch.nn.Linear):
            weight = layer.weight.detach()
            spectral_norm = torch.linalg.matrix_norm(weight, ord=2).item()
            total_lip *= spectral_norm

        elif isinstance(layer, torch.nn.BatchNorm1d):
            gamma = layer.weight.detach()
            running_var = layer.running_var.detach()
            eps = layer.eps
            bn_lip = torch.max(torch.abs(gamma) / torch.sqrt(running_var + eps)).item()
            total_lip *= bn_lip

        elif isinstance(layer, (torch.nn.ReLU, torch.nn.Dropout)):
            total_lip *= 1.0

    y_std = np.asarray(model.y_std).reshape(-1)
    total_lip *= float(np.max(np.abs(y_std)))

    return float(total_lip)

def make_train_val_split(n, val_pct=0.1, seed=None):
    rng = np.random.RandomState(seed)
    indices = np.arange(n, dtype=int)
    rng.shuffle(indices)
    train_cutoff = int(np.round(n * (1 - val_pct)))
    train_indices = indices[:train_cutoff]
    validate_indices = indices[train_cutoff:]
    return train_indices, validate_indices


def set_all_seeds(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    if torch.backends.cudnn.is_available():
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def stable_seed_from_name(name, n, s):
    return (sum(ord(c) for c in name) * 1000003 + n * 1009 + s * 9176) % (2**32)


def get_true_target(func, X, tau=0.5, use_quantile_truth=True):
    """
    Define the ground-truth target used in the test-error calculation
    """
    if use_quantile_truth:
        return np.asarray(func.quantile(X, tau)).reshape(-1)
    else:
        return np.asarray(func.noiseless(X)).reshape(-1)


def fit_best_quantiles(X, y, quantiles=0.5, lossfn = 'marginal',
                    nepochs=100, val_pct=0.1,
                    batch_size=None, target_batch_pct=0.01,
                    min_batch_size=20, max_batch_size=100,
                    verbose=False, lr=1e-1, weight_decay=1e-4, patience=5,
                    init_model=None, splits=None,
                    clip_gradients=False, **kwargs):
    """Keep original training operations and restore the validation-best state."""
    initial_learning_rate = lr

    if batch_size is None:
        batch_size = min(X.shape[0], max(min_batch_size, min(max_batch_size, int(np.round(X.shape[0]*target_batch_pct)))))
        if verbose:
            print('Auto batch size chosen to be {}'.format(batch_size))

    # Standardize the features and response (helps with gradient propagation)
    Xmean = X.mean(axis=0, keepdims=True)
    Xstd = X.std(axis=0, keepdims=True)
    Xstd[Xstd == 0] = 1 # Handle constant features
    ymean, ystd = y.mean(axis=0, keepdims=True), y.std(axis=0, keepdims=True)

    tX = torch.tensor((X - Xmean) / Xstd, dtype=torch.float32, device=device)
    tY = torch.tensor((y - ymean) / ystd, dtype=torch.float32, device=device)
    # Create train/validate splits
    if splits is None:
        indices = np.arange(X.shape[0], dtype=int)
        np.random.shuffle(indices)
        train_cutoff = int(np.round(len(indices)*(1-val_pct)))
        train_indices = indices[:train_cutoff]
        validate_indices = indices[train_cutoff:]
    else:
        train_indices, validate_indices = splits

    if np.isscalar(quantiles):
        quantiles = np.array([quantiles])
    if lossfn == 'geometric':
        quantiles = 2*quantiles - 1

    tquantiles = torch.tensor(quantiles, dtype=torch.float32, device=device)

    # Initialize the model
    model = QuantileNetworkModule(Xmean, Xstd, ymean, ystd, quantiles.shape[0]) if init_model is None else init_model
    model = model.to(device)

    # Setup the SGD method
    optimizer = optim.SGD(model.parameters(), lr=lr, weight_decay=weight_decay, nesterov=True, momentum=0.9)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=1, gamma=0.5)

    # Track progress
    train_losses, val_losses, best_loss = np.zeros(nepochs), np.zeros(nepochs), None
    num_bad_epochs = 0
    best_state, best_epoch = None, None

    if verbose:
        print('ymax and min:', tY.max(), tY.min())

    # Univariate quantile loss
    def quantile_loss(yhat, tidx):
        z = tY[tidx,None] - yhat
        return torch.max(tquantiles[None]*z, (tquantiles[None] - 1)*z)

    # Marginal quantile loss for multivariate response
    def marginal_loss(yhat, tidx):
        z = tY[tidx,:,None] - yhat
        return torch.max(tquantiles[None,None]*z, (tquantiles[None,None] - 1)*z)

    # Geometric quantile loss -- uses a Euclidean unit ball definition of multivariate quantiles
    def geometric_loss(yhat, tidx):
        z = tY[tidx,:,None] - yhat
        return torch.norm(z, dim=1) + (z * tquantiles[None,None]).sum(dim=1)

    # Create the quantile loss function
    if len(tY.shape) == 1 or tY.shape[1] == 1:
        lossfn = quantile_loss
    elif lossfn == 'marginal':
        print('Using marginal loss')
        lossfn = marginal_loss
    elif lossfn == 'geometric':
        print('Using geometric loss')
        lossfn = geometric_loss
            

    # Train the model
    for epoch in range(nepochs):
        if verbose:
            print('\t\tEpoch {}'.format(epoch+1))
            sys.stdout.flush()

        # Track the loss curves
        train_loss = torch.tensor([0.0], device=device)
        for batch_idx, batch in enumerate(batches(train_indices, batch_size, shuffle=True)):
            if len(batch) <= 1:
                continue
            if verbose and (batch_idx % 100 == 0):
                print('\t\t\tBatch {}'.format(batch_idx))
            tidx = torch.tensor(batch, dtype=torch.long, device=device)

            # Set the model to training mode
            model.train()

            # Reset the gradient
            model.zero_grad()

            # Run the model and get the predicted quantiles
            yhat = model(tX[tidx])
            
            # Loss for all quantiles
            loss = lossfn(yhat, tidx).mean()

            # Calculate gradients
            loss.backward()

            # Clip the gradients
            if clip_gradients:
                clip_gradient(model)

            # Apply the update
            # [p for p in model.parameters() if p.requires_grad]
            optimizer.step()

            # Track the loss
            batch_size_actual = len(batch)
            train_loss += loss.data * batch_size_actual

            if np.isnan(loss.item()):
                import warnings
                warnings.warn('NaNs encountered in training model.')
                break

        validate_loss = torch.tensor([0.0], device=device)
        with torch.no_grad():
            for batch_idx, batch in enumerate(batches(validate_indices, batch_size, shuffle=False)):
                tidx = torch.tensor(batch, dtype=torch.long, device=device)
                model.eval()
                yhat = model(tX[tidx])
                validate_loss += lossfn(yhat, tidx).sum()

        train_losses[epoch] = train_loss.item() / float(len(train_indices))
        val_losses[epoch] = validate_loss.item() / float(len(validate_indices))

        # Adjust the learning rate down if the validation performance is bad
        if num_bad_epochs > patience:
            if verbose:
                print('Decreasing learning rate to {}'.format(lr*0.5))
            scheduler.step()
            lr *= 0.5
            num_bad_epochs = 0

        # If the model blew up and gave us NaNs, adjust the learning rate down and restart
        if np.isnan(val_losses[epoch]):
            if verbose:
                print('Network went to NaN. Readjusting learning rate down by 50%')
            return fit_best_quantiles(X, y, quantiles=quantiles, lossfn=lossfn,
                    nepochs=nepochs, val_pct=val_pct,
                    batch_size=batch_size, target_batch_pct=target_batch_pct,
                    min_batch_size=min_batch_size, max_batch_size=max_batch_size,
                    verbose=verbose, lr=lr*0.5, weight_decay=weight_decay, patience=patience,
                    init_model=init_model, splits=splits, **kwargs)

        # Preserve the original <= selection rule, including latest-epoch ties.
        if epoch == 0 or val_losses[epoch] <= best_loss:
            if verbose:
                print('\t\t\tValidation loss improved at epoch {}'.format(epoch+1))
            best_loss = val_losses[epoch]
            best_epoch = epoch + 1
            # Clone all parameters and buffers; later training cannot alter this snapshot.
            best_state = {name: value.detach().cpu().clone()
                          for name, value in model.state_dict().items()}
        else:
            num_bad_epochs += 1
        
        if verbose:
            print('Validation loss: {} Best: {}'.format(val_losses[epoch], best_loss))

    # Restore weights and BatchNorm statistics from the same selected epoch.
    model.load_state_dict(best_state, strict=True)
    model.best_fit_record = {
        'epochs': nepochs, 'batch_size': batch_size, 'initial_learning_rate': float(initial_learning_rate),
        'final_learning_rate': float(optimizer.param_groups[0]['lr']), 'weight_decay': float(weight_decay),
        'momentum': 0.9, 'nesterov': True, 'patience': patience,
        'validation_rule': 'original num_bad_epochs and StepLR.step(val_losses[epoch]) behavior',
        'gradient_clipping': clip_gradients,
        'best_epoch': best_epoch, 'best_standardized_validation_loss': float(best_loss),
        'selection_rule': 'minimum validation loss; latest epoch on ties (<=)',
        'online_train_losses': train_losses.tolist(), 'validation_losses': val_losses.tolist(),
    }
    return model.eval(), train_losses


def checkpoint_path(output_dir, scenario, n, s):
    return Path(output_dir) / 'checkpoint' / scenario / f'n{n}s{s}.pt'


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


def runtime_info(eval_device):
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': str(np.__version__), 'torch': str(torch.__version__),
        'scipy': str(scipy.__version__), 'pandas': str(pd.__version__),
        'cuda': torch.version.cuda, 'device': str(eval_device), 'torch_threads': torch.get_num_threads(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
    }


def regenerate_test_data(checkpoint):
    state = checkpoint['test_rng_state']
    rng = np.random.RandomState(0)
    rng.set_state((state['algorithm'], np.asarray(state['keys'], dtype=np.uint32),
                   state['position'], state['has_gauss'], state['cached_gaussian']))
    config = checkpoint['experiment_config']
    func = SCENARIOS[checkpoint['scenario']]()
    inputs = rng.random_sample(size=(config['n_test'], func.n_in))
    target = get_true_target(func, inputs, config['quantile'], config['use_quantile_truth'])
    for key, value in (('test_inputs', inputs), ('test_target', target)):
        if array_sha256(value) != checkpoint['data_hashes'][key]:
            raise ValueError('Replayed test data differ from the saved record; check versions.')
    return inputs, target


class RawInputPredictor(nn.Module):
    """Differentiable predict(x), including original standardization and rescaling."""
    def __init__(self, network):
        super().__init__()
        self.network = network
        # predict uses NumPy float64 standardization, then a float32 network.
        for name, value in (('x_mean', network.X_means), ('x_std', network.X_stds),
                            ('y_mean', network.y_mean), ('y_std', network.y_std)):
            self.register_buffer(name, torch.as_tensor(np.asarray(value), dtype=torch.float64).clone())

    def forward(self, raw_inputs):
        raw_inputs = raw_inputs.to(torch.float64)
        standardized = ((raw_inputs - self.x_mean) / self.x_std).to(torch.float32)
        output = self.network(standardized).to(torch.float64)
        return output * self.y_std.reshape(1, -1) + self.y_mean.reshape(1, -1)


def load_saved_model(path, eval_device='cpu'):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['experiment'] != 'Q-Network' or checkpoint['model_source'] != 'validation_best':
        raise ValueError('Expected a validation-best Q-Network checkpoint from the paired training script.')
    if model_state_sha256(checkpoint['model_state_dict']) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint state hash mismatch.')
    normalization = {key: value.numpy() for key, value in checkpoint['normalization'].items()}
    for key, value in normalization.items():
        if array_sha256(value) != checkpoint['normalization_hashes'][key]:
            raise ValueError('Checkpoint standardization hash mismatch.')
    model = QuantileNetworkModule(normalization['X_means'], normalization['X_stds'],
                                  normalization['y_mean'], normalization['y_std'], checkpoint['n_out'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.to(eval_device).eval().requires_grad_(False), checkpoint


def run_single_experiment(name, n, s, output_dir=BASE_DIR, nepochs=100, n_test=10000,
                          val_pct=0.1, target_q=0.5, use_quantile_truth=True):
    func = SCENARIOS[name]()
    seed = stable_seed_from_name(name, n, s)
    set_all_seeds(seed)
    X_train_full = np.random.random(size=(n, func.n_in))
    y_train_full = np.asarray(func.sample(X_train_full)).reshape(-1)
    train_idx, val_idx = make_train_val_split(n, val_pct=val_pct, seed=seed)
    model, _ = fit_best_quantiles(
        X_train_full, y_train_full, quantiles=target_q, nepochs=nepochs,
        verbose=False, splits=(train_idx, val_idx), val_pct=val_pct
    )

    X_train_sub = X_train_full[train_idx]
    y_train_sub = y_train_full[train_idx]
    train_preds = model.predict(X_train_sub).reshape(-1)
    train_quantile_loss = quantile_loss_np(y_train_sub, train_preds, tau=target_q)
    baseline_const = np.median(y_train_sub)
    baseline_train_preds = np.full_like(y_train_sub, fill_value=baseline_const, dtype=float)
    baseline_train_error = quantile_loss_np(y_train_sub, baseline_train_preds, tau=target_q)
    train_error = train_quantile_loss / baseline_train_error if baseline_train_error > 0 else float('nan')

    test_rng_state = pack_numpy_rng_state()
    X_test = np.random.random(size=(n_test, func.n_in))
    y_test_true = get_true_target(func, X_test, tau=target_q, use_quantile_truth=use_quantile_truth)
    test_preds = np.asarray(model.predict(X_test)).reshape(-1)
    test_error = empirical_l2_np(y_test_true, test_preds)
    lip_constant = calculate_lipschitz_constant(model)

    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    normalization = {key: torch.from_numpy(np.array(getattr(model, key), copy=True))
                     for key in ('X_means', 'X_stds', 'y_mean', 'y_std')}
    path = checkpoint_path(output_dir, name, n, s)
    metrics = {'train_error': float(train_error), 'test_error': float(test_error), 'Lipschitz': lip_constant}
    metadata = {
        'format_version': 1, 'experiment': 'Q-Network', 'scenario': name, 'n': n, 's': s,
        'run_seed': seed, 'model_source': 'validation_best',
        'selected_epoch': model.best_fit_record['best_epoch'],
        'best_standardized_validation_loss': model.best_fit_record['best_standardized_validation_loss'],
        'epoch_numbering': '1-based', 'n_out': model.n_out,
        'model_state_sha256': model_state_sha256(state), 'checkpoint_file': path.name,
        'normalization_hashes': {key: array_sha256(value.numpy()) for key, value in normalization.items()},
        'experiment_config': {'nepochs': nepochs, 'n_test': n_test, 'val_pct': val_pct,
                              'quantile': target_q, 'use_quantile_truth': use_quantile_truth},
        'input_domain': {'type': 'box', 'lower': 0.0, 'upper': 1.0, 'dimension': func.n_in},
        'data_hashes': {'train_inputs': array_sha256(X_train_full), 'train_responses': array_sha256(y_train_full),
                        'train_indices': array_sha256(train_idx), 'validation_indices': array_sha256(val_idx),
                        'test_inputs': array_sha256(X_test), 'test_target': array_sha256(y_test_true)},
        'test_rng_state': test_rng_state, 'metrics': metrics,
        'training_error_components': {'train_quantile_loss': float(train_quantile_loss),
                                      'train_const_error': float(baseline_train_error)},
        'train_error_definition': 'validation-best-model quantile loss / training-subset median baseline loss',
        'test_error_definition': 'original MSE against the true conditional quantile on an independent test set',
        'fit_record': model.best_fit_record,
        'spectral_scope': 'predict(x) in raw input coordinates and original output units, eval mode',
        'spectral_formula': 'abs(y_std) / min(abs(X_stds)) * product(spectral Linear norms) * product(BatchNorm scales)',
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
        'dependency_sha256': {filename: file_sha256(BASE_DIR / filename)
                              for filename in ('funcs.py', 'neural_model.py', 'utils.py', 'torch_utils.py')},
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state, 'normalization': normalization, **metadata}, path)
    path.with_suffix('.json').write_text(json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8')
    perf_dir = Path(output_dir) / 'perf' / name
    perf_dir.mkdir(parents=True, exist_ok=True)
    result = np.array([[n, train_error, test_error, lip_constant]])
    pd.DataFrame(result, columns=['n', 'train_error', 'test_error', 'Lipschitz']).to_csv(
        perf_dir / f'n{n}s{s}.csv', index=False, header=True
    )
    print(f'Finished {name} n={n} s={s}: train_error={train_error:.6f}, '
          f'test_error={test_error:.6f}, Lipschitz={lip_constant:.6f}')
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--scenarios', nargs='+', choices=list(SCENARIOS), default=list(SCENARIOS))
    parser.add_argument('--n', type=int, nargs='+', default=list(SAMPLE_SIZES))
    parser.add_argument('--s', type=int, nargs='+', default=None)
    parser.add_argument('--repeats', type=int, default=50)
    parser.add_argument('--epochs', type=int, default=100)
    parser.add_argument('--n-test', type=int, default=10000)
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError('At least one training epoch is required.')
    repetitions = args.s if args.s is not None else range(1, args.repeats + 1)
    for name in args.scenarios:
        for n in args.n:
            for s in repetitions:
                run_single_experiment(name, n, s, args.output_dir, args.epochs, args.n_test)


if __name__ == '__main__':
    main()
