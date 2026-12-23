"""Train EMDR-CDE on existing M1/M2/M3 CSV files and save the validation-best model."""
import os
os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["PYTHONHASHSEED"] = "0"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import time
import glob
import random
import numpy as np
import pandas as pd
import argparse
import hashlib
import json
from pathlib import Path
import platform
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.neighbors import KernelDensity
from tqdm import tqdm
import scipy
from scipy.linalg import svd
import sklearn
from torch.optim.lr_scheduler import MultiStepLR
import math


BASE_DIR = Path(__file__).resolve().parent
SCENARIO_DIMENSIONS = {'M1': 1, 'M2': 5, 'M3': 10}
SAMPLE_SIZES = [100, 143, 204, 291, 415, 592, 845, 1206, 1722, 2457, 3507, 5000]


def setup_seed(seed, cuda):
    """
    :param seed: int, the random seed used for the goal of reproducing;
    :param cuda: logical, cuda = TRUE means that cuda is used for the programs;
    :return: NULL;
    """
    torch.manual_seed(seed)
    if cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
    np.random.seed(seed)
    random.seed(seed)


def weight_init(m):
    """
    :param m: The single torch.nn instance;
    :return: NULL;
    """
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight)
        nn.init.constant_(m.bias, 0)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight, 1)
        nn.init.constant_(m.bias, 0)


def mar_random_permute(batch_data):
    """
    :param batch_data: The batch data in torch tensor format;
    :return: The permuted data for the inputted batch data;
    """
    perm_batch_data = batch_data[torch.randperm(batch_data.shape[0])]
    return perm_batch_data


class ConcatLayer(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        return torch.cat((x, y), self.dim)


class CustomSequential(nn.Sequential):
    def forward(self, *input_xy):
        for module in self._modules.values():
            if isinstance(input_xy, tuple):
                input_xy = module(*input_xy)
            else:
                input_xy = module(input_xy)
        return input_xy


class BasicFNN(nn.Module):
    def __init__(self, x_dim, y_dim, width_vec: list = None):
        """
        :param x_dim: The dimension of X;
        :param y_dim: The dimension of Y;
        :param width_vec: The number of units for each hidden layer;
        """
        super(BasicFNN, self).__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.width_vec = width_vec

        modules = []
        if width_vec is None:
            width_vec = [x_dim + y_dim, 16, 8]

        # Network
        for i in range(len(width_vec) - 1):
            modules.append(
                nn.Sequential(
                    nn.Linear(width_vec[i], width_vec[i + 1]),
                    nn.ReLU()))

        net_list = nn.Sequential(*modules, nn.Linear(width_vec[-1], 1))

        self.net = CustomSequential(ConcatLayer(), *net_list)

    def forward(self, x, y):
        return self.net(x, y)


def accuracy_eval(est, true_val):
    """
    :param est: The estimated values in numpy array format;
    :param true_val: The true values in numpy array format;
    :return: The rooted mean squared error between the estimated values
             and true values;
    """
    mse_est = np.sqrt(np.mean((est - true_val) ** 2))
    return mse_est


def lr_bregman(ldr_hat, aug_ldr_hat, loss_type: str = 'LR'):
    """
    :param ldr_hat: The network function outputs using samples from the joint distribution p_XY;
    :param aug_ldr_hat: The network function outputs using samples from the product distribution p_Xp_Y;
    :param loss_type: The Bregman divergence type;
    :return: The loss function value;
    """
    loss_value = 0
    if loss_type == 'LR':
        loss_value = (torch.mean(torch.log(torch.exp(-ldr_hat) + 1)) + torch.mean(torch.log(torch.exp(aug_ldr_hat) + 1)))
    elif loss_type == 'LS':
        loss_value = torch.mean(torch.exp(2 * aug_ldr_hat)) - 2 * torch.mean(torch.exp(ldr_hat))
    elif loss_type == 'KL':
        loss_value = torch.mean(torch.exp(aug_ldr_hat)) - torch.mean(ldr_hat)
    return loss_value


def mine_loss(t, t_marg):
    """
    :param t: The network function outputs using samples from the joint distribution p_XY;
    :param t_marg: The network function outputs using samples from the product distribution p_Xp_Y;
    :return: The loss function value;
    """
    second_term = torch.logsumexp(t_marg, 0) - math.log(t_marg.shape[0])
    return -t.mean() + second_term


def nwj_loss(t, t_marg):
    """
    :param t: The network function outputs using samples from the joint distribution p_XY;
    :param t_marg: The network function outputs using samples from the product distribution p_Xp_Y;
    :return: The loss function value;
    """
    return -t.mean() + torch.exp(t_marg - 1).mean()


def smile_loss(t, t_marg, clip=5):
    """
    :param t: The network function outputs using samples from the joint distribution p_XY;
    :param t_marg: The network function outputs using samples from the product distribution p_Xp_Y;
    :param clip: The output clipping level (Float);
    :return: The loss function value;
    """
    t = torch.clamp(t, -clip, clip)
    t_marg = torch.clamp(t_marg, -clip, clip)
    return -t.mean() + (torch.logsumexp(t_marg, 0) - math.log(t_marg.shape[0]))


class EnsembleEst(object):

    def __init__(self, loss_type, sub_loss_type=None, **kwargs):
        self.loss_type = loss_type  # The loss type for a specific method
        self.sub_loss_type = sub_loss_type  # The sub loss type for our proposed method using different divergences
        self.args = kwargs['args']
        self.model = kwargs['model']
        self.optimizer = kwargs['optimizer']
        self.best_model_name = kwargs['best_model']

    # Define the adopted loss function in this class
    def used_loss(self, t, t_marg):
        """
        :param t: The network function outputs using samples from the joint distribution p_XY;
        :param t_marg: The network function outputs using samples from the product distribution p_Xp_Y;
        :return: The loss function value;
        """
        loss_value = 0
        if self.loss_type == 'lrb':  # The loss function for our proposed method
            loss_value = lr_bregman(t, t_marg, self.sub_loss_type)
        elif self.loss_type == 'mine':  # The loss function of MINE method
            loss_value = mine_loss(t, t_marg)
        elif self.loss_type == 'nwj':  # The loss function of NWJ method
            loss_value = nwj_loss(t, t_marg)
        elif self.loss_type == 'smile':  # The loss function of SMILE method
            loss_value = smile_loss(t, t_marg, clip=5)
        return loss_value

    def compute_lipschitz_constant(self):
        """
        Compute the original spectral upper bound for the raw BasicFNN score t(y,x).
        """
        lipschitz_product = 1.0

        # Iterate over all submodules of the model
        for module in self.model.modules():
            if isinstance(module, nn.Linear):
                # Extract the weight matrix and convert it to a NumPy array
                weight = module.weight.detach().cpu().numpy()
                # Compute the spectral norm
                s = svd(weight, full_matrices=False, compute_uv=False)
                spectral_norm = s[0]
                lipschitz_product *= spectral_norm

            elif isinstance(module, nn.ReLU):
                # The Lipschitz constant of the ReLU activation function
                lipschitz_product *= 1.0

            elif isinstance(module, nn.LeakyReLU):
                lipschitz_product *= max(1.0, abs(module.negative_slope))

            elif isinstance(module, nn.ELU):
                lipschitz_product *= max(1.0, abs(module.alpha))

            elif isinstance(module, (nn.Sigmoid, nn.Tanh)):
                # Tanh L=1, Sigmoid L=0.25
                if isinstance(module, nn.Sigmoid):
                    lipschitz_product *= 0.25
                else:
                    lipschitz_product *= 1.0

        return float(lipschitz_product)

    # Function for network training using early stopping and learning rate decaying method
    def train_scheduler(self, train_loader, val_loader, test_loader, lr_milestones, save_net_ind=True):
        """
        :param train_loader: The dataloader instance for the training data with a batch size setup;
        :param lr_milestones: The epoch points where the learning rate decays;
        :param val_loader: The dataloader instance for the validation data without a batch size setup;
        :param save_net_ind: The indicator to determine whether to save the output network;
        :return: The estimated mutual information based on training data;
        """
        best_state = None
        best_epoch = None
        validation_losses = []
        best_val_loss = None
        total_train_loss_accum = 0.0
        total_train_batches = 0
        n_iter = 0

        scheduler = MultiStepLR(self.optimizer, milestones=lr_milestones, gamma=0.2)
        for epoch_counter in range(self.args.epochs):
            # --- Training ---
            self.model.train()
            for batch_x_data, batch_y_data in train_loader:
                t = self.model(batch_x_data, batch_y_data)
                batch_permu_y_data = mar_random_permute(batch_y_data)
                t_marg = self.model(batch_x_data, batch_permu_y_data)

                train_loss_value = self.used_loss(t, t_marg)

                self.optimizer.zero_grad()
                train_loss_value.backward()
                self.optimizer.step()

                total_train_loss_accum += train_loss_value.item()
                total_train_batches += 1

            # --- Validation ---
            self.model.eval()
            val_loss_sum = 0.0
            val_batches = 0

            with torch.no_grad():
                for val_x_data, val_y_data in val_loader:
                    t = self.model(val_x_data, val_y_data)
                    val_permu_y_data = mar_random_permute(val_y_data)
                    t_marg = self.model(val_x_data, val_permu_y_data)

                    val_loss_sum += self.used_loss(t, t_marg).item()
                    val_batches += 1

            current_val_loss = val_loss_sum / val_batches if val_batches > 0 else 0
            validation_losses.append(float(current_val_loss))

            scheduler.step()

            # Track every eligible epoch; <= preserves the original tie rule.
            if best_val_loss is None or current_val_loss <= best_val_loss:
                best_val_loss = current_val_loss
                best_epoch = epoch_counter + 1
                n_iter = 0
                best_state = {name: value.detach().cpu().clone()
                              for name, value in self.model.state_dict().items()}
            else:
                n_iter += 1

            if n_iter >= self.args.patience:
                print("Early stopping at Epoch:", epoch_counter)
                break

        # Restore exactly the validation-best weights before every reported metric.
        self.model.load_state_dict(best_state, strict=True)
        self.model.eval()
        self.training_record = {
            'epochs_run': epoch_counter + 1, 'best_epoch': best_epoch,
            'best_validation_loss': float(best_val_loss), 'validation_losses': validation_losses,
            'selection_rule': 'minimum observed validation loss; latest epoch on ties (<=)',
            'legacy_online_train_average': total_train_loss_accum / total_train_batches,
        }
        # Capture states before the original randomized train/test loss evaluations.
        self.evaluation_rng_state = {
            'torch_cpu': torch.get_rng_state().clone(),
            'torch_cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            'train_loader_generator': train_loader.dl.generator.get_state().clone(),
            'test_loader_generator': test_loader.dl.generator.get_state().clone(),
        }

        # B. Compute the training error
        train_loss_sum = 0.0
        train_batches = 0
        with torch.no_grad():
            for train_x, train_y in train_loader:
                t = self.model(train_x, train_y)
                permu_y = mar_random_permute(train_y)
                t_marg = self.model(train_x, permu_y)

                train_loss = self.used_loss(t, t_marg)
                train_loss_sum += train_loss.item()
                train_batches += 1

        final_train_error = train_loss_sum / train_batches if train_batches > 0 else 0.0

        # C. Compute the test error
        test_loss_sum = 0.0
        test_batches = 0
        with torch.no_grad():
            for test_x, test_y in test_loader:
                t = self.model(test_x, test_y)
                permu_y = mar_random_permute(test_y)
                t_marg = self.model(test_x, permu_y)

                test_loss = self.used_loss(t, t_marg)
                test_loss_sum += test_loss.item()
                test_batches += 1

        final_test_error = test_loss_sum / test_batches if test_batches > 0 else 0.0

        # D. Compute the spectral Lipschitz upper bound
        final_lip = self.compute_lipschitz_constant()

        print(
            f"Final Results -> Train Error (Avg): {final_train_error:.4f}, Test Error: {final_test_error:.4f}, Spectral Upper Bound: {final_lip:.4f}")

        return final_train_error, final_test_error, final_lip


def checkpoint_path(output_dir, scenario, n, seed):
    return Path(output_dir) / 'checkpoint' / f'{scenario}_cde' / f'n{n}_s{seed}.pt'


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


def runtime_info(eval_device):
    return {
        'python': platform.python_version(), 'platform': platform.platform(),
        'numpy': str(np.__version__), 'pandas': str(pd.__version__),
        'torch': str(torch.__version__), 'scipy': str(scipy.__version__),
        'scikit_learn': str(sklearn.__version__), 'cuda': torch.version.cuda,
        'device': str(eval_device), 'torch_threads': torch.get_num_threads(),
        'cudnn_deterministic': torch.backends.cudnn.deterministic,
        'cudnn_benchmark': torch.backends.cudnn.benchmark,
        'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
        'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG'),
    }


def save_result_row(path, row):
    """Write one row per (n, seed) file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row]).to_csv(path, index=False)


def load_saved_model(path, eval_device='cpu'):
    """Load the selected score network without fitting another estimator."""
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    if checkpoint['experiment'] != 'EMDR-CDE' or checkpoint['model_source'] != 'validation_best':
        raise ValueError('Expected a validation-best EMDR-CDE checkpoint.')
    if model_state_sha256(checkpoint['model_state_dict']) != checkpoint['model_state_sha256']:
        raise ValueError('Checkpoint parameter hash mismatch.')
    config = checkpoint['model_config']
    model = BasicFNN(config['response_dimension'], config['covariate_dimension'], config['width_vec'])
    model.load_state_dict(checkpoint['model_state_dict'], strict=True)
    return model.to(eval_device).eval().requires_grad_(False), checkpoint


def load_test_data(checkpoint):
    """Use the recorded float32 test pairs, with y kept fixed during perturbations."""
    inputs, targets = checkpoint['test_inputs'], checkpoint['test_targets']
    for key, tensor in (('x', inputs), ('y', targets)):
        if tensor_sha256(tensor) != checkpoint['test_data_hashes'][key]:
            raise ValueError('Saved test-data hash mismatch.')
    return inputs, targets



# ==================== Global Random Seed Configuration ====================
def set_global_seed(seed: int) -> None:
    seed = int(seed)

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass

    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
if torch.cuda.is_available():
    torch.backends.cudnn.benchmark = True


class DeviceDataLoader:
    def __init__(self, dl, device):
        self.dl = dl
        self.device = device

    def __iter__(self):
        for batch in self.dl:
            yield [x.to(self.device, non_blocking=False) for x in batch]

    def __len__(self):
        return len(self.dl)


def train_one_epoch_cde(n_train, seed, args, save_path_net=None, scenario='M1'):
    set_global_seed(seed)
    setup_seed(seed, False)
    set_global_seed(seed)

    # --- 1. Load the data ---
    data_dir = Path(args.data_dir).resolve() / scenario
    data_paths = {'train': data_dir / 'train' / f'n{n_train}_s{seed}.csv',
                  'valid': data_dir / 'valid' / f'valid_s{seed}.csv',
                  'test': data_dir / 'test' / f'test_s{seed}.csv'}
    train_df = pd.read_csv(data_paths['train'])
    valid_df = pd.read_csv(data_paths['valid'])
    test_df = pd.read_csv(data_paths['test'])

    feat_cols = [c for c in train_df.columns if 'feature_' in c]
    if len(feat_cols) != SCENARIO_DIMENSIONS[scenario]:
        raise ValueError(f'{scenario} requires {SCENARIO_DIMENSIONS[scenario]} feature columns.')
    x_train = train_df[feat_cols].values
    y_train = train_df['target'].values.reshape(-1, 1)
    x_val = valid_df[feat_cols].values
    y_val = valid_df['target'].values.reshape(-1, 1)

    x_test = test_df[feat_cols].values
    y_test = test_df['target'].values.reshape(-1, 1)
    cond_mean_test = test_df['cond_mean'].values.reshape(-1, 1)
    cond_std_test = test_df['cond_std'].values.reshape(-1, 1)

    test_n = x_test.shape[0]

    # --- 2. Restore KDE-based evaluation  ---
    y_bandwid = 1.63 * np.std(y_train) * (n_train ** (-1 / 3))
    y_kde = KernelDensity(kernel='gaussian', bandwidth=y_bandwid).fit(y_train)

    # --- 3. Prepare the PyTorch datasets ---
    train_dat = TensorDataset(torch.from_numpy(y_train).float(), torch.from_numpy(x_train).float())
    val_dat = TensorDataset(torch.from_numpy(y_val).float(), torch.from_numpy(x_val).float())
    test_dat = TensorDataset(torch.from_numpy(y_test).float(), torch.from_numpy(x_test).float())

    g_train = torch.Generator()
    g_train.manual_seed(seed)

    g_val = torch.Generator()
    g_val.manual_seed(seed + 1)

    g_test = torch.Generator()
    g_test.manual_seed(seed + 2)

    train_loader_base = DataLoader(train_dat, batch_size=args.batch_size, shuffle=True, pin_memory=False, num_workers=0, generator=g_train, worker_init_fn=seed_worker)
    val_loader_base = DataLoader(val_dat, batch_size=len(val_dat), shuffle=False, pin_memory=False, num_workers=0, generator=g_val, worker_init_fn=seed_worker)
    test_loader_base = DataLoader(test_dat, batch_size=args.batch_size, shuffle=False, pin_memory=False, num_workers=0, generator=g_test, worker_init_fn=seed_worker)

    trainloader = DeviceDataLoader(train_loader_base, device)
    val_loader = DeviceDataLoader(val_loader_base, device)
    test_loader = DeviceDataLoader(test_loader_base, device)

    # --- 4. Initialize the network ---
    x_dim = x_train.shape[1]
    widths_array = [[8, 8], [64, 64], [32, 32, 32]]
    list_id = args.model_type - 1
    width_vec = [x_dim + 1, ] + widths_array[list_id]

    set_global_seed(seed)

    mdr_net = BasicFNN(1, x_dim, width_vec).to(device)
    mdr_net.apply(weight_init)

    # --- 5. Train the model ---
    lr_milestones = [200, 400, 600]
    optimizer = torch.optim.Adam(mdr_net.parameters(), lr=args.lr, weight_decay=args.wd)
    path = checkpoint_path(args.output_dir, scenario, n_train, seed)
    best_model_name = str(path)

    est = EnsembleEst(
        loss_type=args.Loss_type,
        sub_loss_type=args.Sub_loss_type,
        model=mdr_net,
        optimizer=optimizer,
        best_model=best_model_name,
        args=args
    )

    train_error_val, test_error_val, lipschitz_val = est.train_scheduler(
        train_loader=trainloader,
        val_loader=val_loader,
        test_loader=test_loader,
        lr_milestones=lr_milestones
    )

    # --- 6. Evaluation ---
    mdr_net.eval()

    # 6.1 Compute the CDE errors
    n_grid = 1000
    y_grid = np.linspace(y_test.min(), y_test.max(), n_grid)[:-1].reshape((-1, 1))
    ty_test = torch.from_numpy(y_grid).float().to(device)
    log_density_y = y_kde.score_samples(y_grid).reshape((-1, 1))

    one_vec = torch.ones((n_grid - 1, 1)).to(device)
    est_cmean_array = np.zeros((test_n, 1))
    est_cstd_array = np.zeros((test_n, 1))

    with torch.no_grad():
        for j in range(test_n):
            tx_test = torch.from_numpy(x_test[j]).float().to(device) * one_vec

            output = mdr_net(ty_test, tx_test).cpu().numpy()
            temp = np.exp(output)

            est_cde = temp * np.exp(log_density_y)

            est_cmean = (y_test.max() - y_test.min()) / (n_grid - 1) * np.sum(y_grid * est_cde)
            est_cmean_array[j] = est_cmean

            est_cstd = np.sqrt(
                (y_test.max() - y_test.min()) / (n_grid - 1) * np.sum((y_grid - est_cmean) ** 2 * est_cde))
            est_cstd_array[j] = est_cstd

    cmean_mse = accuracy_eval(est_cmean_array, cond_mean_test) ** 2
    cstd_mse = accuracy_eval(est_cstd_array, cond_std_test) ** 2

    result = {
        'n_train': n_train,
        'seed': seed,
        'train_error_cpc': train_error_val,
        'test_error_cpc': test_error_val,
        'lipschitz upper bound': lipschitz_val,
        'mean_mse': cmean_mse,
        'std_mse': cstd_mse
    }
    state = {name: value.detach().cpu().clone() for name, value in mdr_net.state_dict().items()}
    test_inputs = torch.from_numpy(x_test).float()
    test_targets = torch.from_numpy(y_test).float()
    metadata = {
        'format_version': 1, 'experiment': 'EMDR-CDE', 'scenario': scenario,
        'n_train': n_train, 'seed': seed, 'run_seed': seed,
        'model_source': 'validation_best', 'selected_epoch': est.training_record['best_epoch'],
        'best_validation_loss': est.training_record['best_validation_loss'], 'epoch_numbering': '1-based',
        'model_config': {'response_dimension': 1, 'covariate_dimension': x_dim, 'width_vec': width_vec},
        'model_state_sha256': model_state_sha256(state), 'checkpoint_file': path.name,
        'feature_columns': feat_cols,
        'input_domain': {'type': 'box', 'lower': -2.5, 'upper': 2.5, 'dimension': x_dim,
                         'source': 'cde_sim_datasets: independently truncated normal covariates'},
        'measurement_target': 'raw score t(y,x); x derivatives and perturbations hold y fixed',
        'spectral_formula': 'product of all Linear-layer spectral norms; ReLU factors are one',
        'spectral_scope': 'joint (y,x) bound, also valid in x for every fixed y',
        'data_files': {key: {'path': str(value), 'sha256': file_sha256(value)} for key, value in data_paths.items()},
        'test_data_hashes': {'x': tensor_sha256(test_inputs), 'y': tensor_sha256(test_targets)},
        'training_config': {'batch_size': args.batch_size, 'lr': args.lr, 'weight_decay': args.wd,
                            'epochs_requested': args.epochs, 'patience': args.patience,
                            'network_model_type': args.model_type, 'loss_type': args.Loss_type,
                            'sub_loss_type': args.Sub_loss_type, 'lr_milestones': lr_milestones,
                            'scheduler_gamma': 0.2, 'train_loader_seed': seed,
                            'validation_loader_seed': seed + 1, 'test_loader_seed': seed + 2},
        'training_record': est.training_record,
        'metrics': {key: float(result[key]) for key in ('train_error_cpc', 'test_error_cpc', 'lipschitz upper bound')},
        'error_definition': 'original average of selected-loss batch means, with original random marginal permutations',
        'density_diagnostics': {'mean_mse': float(cmean_mse), 'std_mse': float(cstd_mse),
                                'kde_bandwidth': float(y_bandwid), 'response_grid_size': n_grid - 1},
        'environment': runtime_info(device), 'script_sha256': file_sha256(__file__),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({'model_state_dict': state, 'test_inputs': test_inputs, 'test_targets': test_targets,
                'evaluation_rng_state': est.evaluation_rng_state, **metadata}, path)
    path.with_suffix('.json').write_text(json.dumps(metadata, sort_keys=True, indent=2), encoding='utf-8')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--batch_size', default=500, type=int)
    parser.add_argument('--lr', default=0.001, type=float)
    parser.add_argument('--wd', default=0.001, type=float)
    parser.add_argument('--epochs', default=800, type=int)
    parser.add_argument('--model_type', default=1, type=int, choices=[1, 2, 3],
                        help='Original architecture choice: 1=[8,8], 2=[64,64], 3=[32,32,32].')
    parser.add_argument('--Loss_type', default='lrb', type=str)
    parser.add_argument('--Sub_loss_type', default='LR', type=str)
    parser.add_argument('--patience', default=100, type=int)
    parser.add_argument('--models', nargs='+', choices=list(SCENARIO_DIMENSIONS), default=list(SCENARIO_DIMENSIONS))
    parser.add_argument('--n', nargs='+', type=int, default=list(SAMPLE_SIZES))
    parser.add_argument('--seeds', nargs='+', type=int, default=None)
    parser.add_argument('--repeats', type=int, default=50, help='Seeds 0 through repeats-1.')
    parser.add_argument('--data-dir', type=Path, default=BASE_DIR / 'data')
    parser.add_argument('--output-dir', type=Path, default=BASE_DIR)
    args = parser.parse_args()
    if args.epochs < 1:
        raise ValueError('At least one training epoch is required.')
    seeds = args.seeds if args.seeds is not None else range(args.repeats)

    print(f"Starting CDE Estimation (Full Metrics) on {device}...")

    for scenario in args.models:
        for n in args.n:
            scenario_dir = Path(args.output_dir) / 'perf' / f'{scenario}_cde'
            pbar = tqdm(seeds, desc=f'Training {scenario} n={n}')
            for seed in pbar:
                set_global_seed(seed)
                res = train_one_epoch_cde(n, seed, args, scenario=scenario)
                result_file = scenario_dir / f'n{n}s{seed}.csv'
                columns = ['n_train', 'seed', 'train_error_cpc', 'test_error_cpc', 'lipschitz upper bound']
                save_result_row(result_file, {key: res[key] for key in columns})
                pbar.set_postfix({'Lip Upper Bound': f"{res['lipschitz upper bound']:.2f}", 'MSE': f"{res['mean_mse']:.4f}"})
            print(f'Saved results in {scenario_dir} for n={n}')


if __name__ == '__main__':
    main()
