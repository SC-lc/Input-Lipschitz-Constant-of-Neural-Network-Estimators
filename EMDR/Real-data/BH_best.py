"""Boston Housing EMDR with the BH optimizer and CDE scoring and selection."""
import os
import random

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.linalg import svd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from data_generator import BostonHousing


def setup_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def seed_worker(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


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


# As in CDE, the product bounds the score on the standardized joint (Y, X) input.
# Each ReLU contributes a factor of one.
def compute_lipschitz(model):
    lip = 1.0
    with torch.no_grad():
        for module in model.modules():
            if isinstance(module, nn.Linear):
                w = module.weight.detach().cpu().numpy()
                s = svd(w, full_matrices=False, compute_uv=False)
                lip *= s[0]
    return float(lip)


# This class is used for concatenating two tensors
class ConcatLayer(nn.Module):
    def __init__(self, dim=-1):
        super().__init__()
        self.dim = dim

    def forward(self, x, y):
        return torch.cat((x, y), self.dim)


# This class is used for unzipping the zipped input induced from two tensors
class CustomSequential(nn.Sequential):
    def forward(self, *input_xy):
        for module in self._modules.values():
            if isinstance(input_xy, tuple):
                input_xy = module(*input_xy)
            else:
                input_xy = module(input_xy)
        return input_xy


# Class to define the fully connected feedforward neural networks
class bregmanFNN(nn.Module):

    def __init__(self, X_dim, Z_dim, width_vec: list = None):
        """
        :param X_dim: The dimension of X;
        :param Z_dim: The dimension of Z;
        :param width_vec: The number of units for each hidden layer;
        """
        super(bregmanFNN, self).__init__()
        self.X_dim = X_dim
        self.Z_dim = Z_dim
        self.width_vec = width_vec

        modules = []
        if width_vec is None:
            width_vec = [X_dim + Z_dim, 16, 8]

        # Network
        for i in range(len(width_vec) - 1):
            modules.append(
                nn.Sequential(
                    nn.Linear(width_vec[i], width_vec[i + 1]),
                    nn.ReLU()))

        T = nn.Sequential(*modules, nn.Linear(width_vec[-1], 1))

        self.net = CustomSequential(ConcatLayer(), *T)

    def forward(self, x, z):
        Ratio_est = self.net(x, z)
        return Ratio_est


# The proposed LR Bregman-divergence-based loss
def lr_bregman(D_hat, aug_D_hat):
    """
    :param D_hat: The network function outputs using samples from the joint distribution p_XY;
    :param aug_D_hat: The network function outputs using samples from the product distribution p_Xp_Y;
    :return: The loss function value;
    """
    Loss = torch.mean(torch.log(torch.exp(-D_hat) + 1)) + torch.mean(torch.log(torch.exp(aug_D_hat) + 1))
    return Loss


def mar_random_permute(batch_data):
    """
    :param batch_data: The batch data in torch tensor format;
    :return: The permuted data for the inputted batch data;
    """
    perm_batch_data = batch_data[torch.randperm(batch_data.shape[0])]
    return perm_batch_data


@torch.no_grad()
def compute_dataset_bregman_loss(model, loader):
    """Apply the CDE evaluation rule to every batch without resetting any seed."""
    device = next(model.parameters()).device
    model.eval()
    loss_sum = 0.0
    for y_data, x_data in loader:
        y_data = y_data.to(device)
        x_data = x_data.to(device)
        # The CDE loaders yield (Y, X) and permute the second tensor as whole rows.
        joint = model(y_data, x_data)
        marginal = model(y_data, mar_random_permute(x_data))
        loss = lr_bregman(joint, marginal).item()
        if not np.isfinite(loss):
            # The direct exp calculation can overflow on extreme held-out scores.
            # Use the equivalent stable formula only in that case.
            loss = (nn.functional.softplus(-joint).mean()
                    + nn.functional.softplus(marginal).mean()).item()
        if not np.isfinite(loss):
            raise FloatingPointError("The Bregman evaluation loss is not finite.")
        loss_sum += loss
    # Match CDE's mean of batch means, including a shorter last batch.
    return loss_sum / len(loader)


def train_with_es(trainloader, val_loader, mdr_net, optimizer, device):
    """Keep the original BH update, then use the CDE loss for validation."""
    mdr_net.train()
    running_train_loss = 0.0
    train_batches = 0

    for mini_ydata, mini_xdata in trainloader:
        mini_ydata = mini_ydata.to(device)
        mini_xdata = mini_xdata.to(device)

        optimizer.zero_grad()
        loss_joint = mdr_net(mini_ydata, mini_xdata)
        # Only the BH optimization step permutes responses.
        permuted_y = mini_ydata[torch.randperm(mini_ydata.shape[0], device=mini_ydata.device), :]
        loss_marg = mdr_net(permuted_y, mini_xdata)
        loss = lr_bregman(loss_joint, loss_marg)
        loss.backward()
        optimizer.step()

        running_train_loss += loss.item()
        train_batches += 1

    avg_train_loss = running_train_loss / train_batches if train_batches > 0 else 0.0
    val_loss = compute_dataset_bregman_loss(mdr_net, val_loader)
    return avg_train_loss, val_loss


def fit_best_model(model, trainloader, val_loader, optimizer, device, num_epochs, patience):
    """Consider every epoch. Keep the latest minimum when validation losses tie."""
    best_loss = float('inf')
    best_epoch = 0
    best_state = None
    stale_epochs = 0
    for epoch in range(1, num_epochs + 1):
        _, val_loss = train_with_es(trainloader, val_loader, model, optimizer, device)
        if val_loss <= best_loss:
            best_loss = val_loss
            best_epoch = epoch
            stale_epochs = 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale_epochs += 1
        if stale_epochs >= patience:
            break

    model.load_state_dict(best_state, strict=True)
    model.eval()
    return best_epoch, best_loss, epoch


def main():
    # 1. Specify the experimental configuration
    full_seed = 12345
    num_repeats = 50
    batchsize = 200
    num_epochs = 1000
    learning_rate = 0.01  # Constant for every sample size and every epoch.
    wd = 0.001
    patience = 300
    dataname = 'BH'

    # Output paths
    data_save_path = './perf'
    model_save_path = './data/SavedNet'

    if not os.path.exists(data_save_path):
        os.makedirs(data_save_path, exist_ok=True)
    if not os.path.exists(model_save_path):
        os.makedirs(model_save_path, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 2. Load the complete dataset
    data_loader = BostonHousing()
    X_full, Y_full = data_loader.get_target_feature_split()

    # 3. Construct a fixed test set (20%)
    X_train_total, X_test, Y_train_total, Y_test = train_test_split(
        X_full, Y_full, test_size=0.2, random_state=full_seed
    )

    n_train_total_samples = X_train_total.shape[0]
    n_val = int(n_train_total_samples * 0.2)
    n_train_pool = n_train_total_samples - n_val

    n_train_values = [10, 13, 16, 21, 27, 35, 44, 57, 73, 94, 120, 154, 197, 253, 324]

    print(f"Total Train Pool: {n_train_pool}, Test Set: {X_test.shape[0]}")

    # 4. Main experimental loop
    for n in n_train_values:
        if n > n_train_pool:
            print(f"Skipping n={n} (exceeds pool {n_train_pool})")
            continue

        print(f"\n=== Processing Sample Size n = {n} ===")

        for i in range(num_repeats):
            # Set a distinct random seed for each replication
            current_seed = 42 + i * 100
            setup_seed(current_seed)

            # --- Data preparation ---
            # 4.1 Split the data into a validation set and a training pool
            indices = np.random.permutation(n_train_total_samples)
            val_indices = indices[:n_val]
            train_pool_indices = indices[n_val:]

            X_val_curr = X_train_total[val_indices]
            Y_val_curr = Y_train_total[val_indices]

            X_train_pool = X_train_total[train_pool_indices]
            Y_train_pool = Y_train_total[train_pool_indices]

            # 4.2 Select ``n`` samples from the training pool
            X_train_curr = X_train_pool[:n]
            Y_train_curr = Y_train_pool[:n]

            x_pre_scaler = StandardScaler()
            x_train_std = x_pre_scaler.fit_transform(X_train_curr)
            x_val_std = x_pre_scaler.transform(X_val_curr)
            x_test_std = x_pre_scaler.transform(X_test)

            y_pre_scaler = StandardScaler()
            y_train_std = y_pre_scaler.fit_transform(Y_train_curr)
            y_val_std = y_pre_scaler.transform(Y_val_curr)
            y_test_std = y_pre_scaler.transform(Y_test)

            # DataLoader
            curr_batchsize = min(batchsize, n)
            train_dat = TensorDataset(torch.from_numpy(y_train_std).float(), torch.from_numpy(x_train_std).float())
            g = torch.Generator()
            g.manual_seed(current_seed)
            trainloader = DataLoader(
                train_dat, batch_size=curr_batchsize, shuffle=True, drop_last=False,
                num_workers=0, generator=g, worker_init_fn=seed_worker
            )

            # Independent loader generators follow CDE's seed offsets. The global
            # permutation stream continues across validation and final evaluation.
            val_dat = TensorDataset(torch.from_numpy(y_val_std).float(), torch.from_numpy(x_val_std).float())
            val_loader = DataLoader(
                val_dat, batch_size=len(val_dat), shuffle=False, num_workers=0,
                generator=torch.Generator().manual_seed(current_seed + 1), worker_init_fn=seed_worker
            )
            test_dat = TensorDataset(torch.from_numpy(y_test_std).float(), torch.from_numpy(x_test_std).float())
            test_loader = DataLoader(
                test_dat, batch_size=batchsize, shuffle=False, num_workers=0,
                generator=torch.Generator().manual_seed(current_seed + 2), worker_init_fn=seed_worker
            )

            # Model initialization
            x_dim = X_train_curr.shape[1]
            width_vec = [x_dim + 1, 16, 16]
            mdr_net = bregmanFNN(1, x_dim, width_vec).to(device)
            mdr_net.apply(weight_init)

            optimizer = torch.optim.Adam(mdr_net.parameters(), lr=learning_rate, weight_decay=wd)
            best_epoch, best_val_loss, epochs_run = fit_best_model(
                mdr_net, trainloader, val_loader, optimizer, device, num_epochs, patience
            )

            # The restored state is shared by all three metrics and the saved weights.
            best_train_error = compute_dataset_bregman_loss(mdr_net, trainloader)
            best_test_error = compute_dataset_bregman_loss(mdr_net, test_loader)
            best_lipschitz = compute_lipschitz(mdr_net)

            # Keep the original BH state_dict format, with one file per run.
            best_model_file = os.path.join(model_save_path, f'{dataname}_n{n}rep{i}_MDRNET.pt')
            torch.save({key: value.detach().cpu() for key, value in mdr_net.state_dict().items()},
                       best_model_file)

            # --- Save the result of the current replication to a separate file ---
            filename = f"n{n}rep{i}.csv"
            filepath = os.path.join(data_save_path, filename)

            # Construct a DataFrame with one row and three columns
            result_df = pd.DataFrame(
                [[best_train_error, best_test_error, best_lipschitz]],
                columns=['train_error', 'test_error', 'Lipschitz']
            )

            result_df.to_csv(filepath, index=False)

            print(
                f"  Saved {filename}: Best epoch={best_epoch}/{epochs_run}, "
                f"Validation={best_val_loss:.6f}, Train={best_train_error:.4f}, Test={best_test_error:.4f}, Lip={best_lipschitz:.4f}")


if __name__ == '__main__':
    main()
