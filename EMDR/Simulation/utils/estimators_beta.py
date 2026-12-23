"""
This Python script contains the functions and training procedure for the proposed method
and competitors.
"""
from .basic_utils import mar_random_permute, save_checkpoint, setup_seed
from .loss_fun_utils import *
import random
import torch
import torch.nn as nn
import numpy as np
from scipy.linalg import svd
import copy
import math
import itertools
from torch.optim.lr_scheduler import MultiStepLR


def generate_multi_indices(p_dim, k):
    """
    Generate all multi-indices alpha satisfying |alpha| = k.
    """
    if k == 0:
        return [tuple([0] * p_dim)]
        
    multi_indices = []
    for alpha in itertools.product(range(k + 1), repeat=p_dim):
        if sum(alpha) == k:
            multi_indices.append(alpha)

    return multi_indices
    
def compute_mixed_derivative_yx(model, y, x, alpha):
    """
    Compute D_x^alpha f(y, x), where the derivative is taken with respect to x.
    """
    x = x.clone().detach().requires_grad_(True)
    y = y.clone().detach()

    output = model(y, x)

    if output.dim() > 1 and output.shape[1] == 1:
        output = output.squeeze(1)
    else:
        output = output.squeeze()

    # If |alpha| = 0, then D^alpha f = f.
    if sum(alpha) == 0:
        return output
        
    derivative = output

    for dim, order in enumerate(alpha):
        for _ in range(order):
            grad = torch.autograd.grad(
                outputs=derivative.sum(),
                inputs=x,
                create_graph=True,
                retain_graph=True
            )[0]
            derivative = grad[:, dim]

    return derivative

# This class contains the training procedure for each among our proposed method,
# the MINE, NWJ, and SMILE methods
class EnsembleEst(object):

    def __init__(self, loss_type, sub_loss_type=None, **kwargs):
        self.loss_type = loss_type  # The loss type for a specific method
        self.sub_loss_type = sub_loss_type # The sub loss type for our proposed method using different divergences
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

    
    def compute_holder_constants(self, test_loader, beta=1.0, n_points=1000, n_perturb=1000, noise_std=0.1, seed=None):
        """
        Compute the Holder smoothness constant for a specific beta

        Parameters
        ----------
        test_loader : DataLoader
            Data loader that provides the test samples used for evaluation.
        beta : float, optional
            Holder exponent. Only one beta value is evaluated each time.
        n_points : int, optional
            Number of test points randomly selected as centers for the local
            perturbation analysis.
        n_perturb : int, optional
            Number of perturbations generated around each selected center point.
        noise_std : float, optional
            Standard deviation of the Gaussian perturbations.

        Returns
        -------
        float
            Empirical Holder constant for the specified beta.
        """
        self.model.eval()
        device = next(self.model.parameters()).device
        
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed(seed)
                torch.cuda.manual_seed_all(seed)
                
            torch.backends.cudnn.benchmark = False
            torch.backends.cudnn.deterministic = True
            
            if device.type == "cuda":
                holder_generator = torch.Generator(device=device)
                
            else:
                holder_generator = torch.Generator()
                
            holder_generator.manual_seed(seed)
            
        else:
            holder_generator = None
        
        # 1. Collect the test data
        all_y = []
        all_x = []
        
        with torch.no_grad():
            for batch in test_loader:
                if isinstance(batch, list):
                    y_batch, x_batch = batch[0], batch[1]
                else:
                    y_batch, x_batch = batch[0], batch[1]
                all_y.append(y_batch)
                all_x.append(x_batch)
        
        all_y = torch.cat(all_y, dim=0).to(device)
        all_x = torch.cat(all_x, dim=0).to(device)
        
        n_samples = all_x.shape[0]
        actual_n_points = min(n_samples, n_points)
        
        # Randomly sample the indices
        perm = torch.randperm(
           n_samples,
           device=device,
           generator=holder_generator
           )
        idx = perm[:actual_n_points]
        
        selected_y = all_y[idx]
        selected_x = all_x[idx]

        # Decompose beta = k + s
        if abs(beta - round(beta)) < 1e-12:
            k = int(round(beta)) - 1
            s = 1.0
        else:
            k = int(math.floor(beta))
            s = beta - k

        p_dim = all_x.shape[1]
        multi_indices = generate_multi_indices(p_dim, k)
        
        holder_constant = 0.0
        
        print(f"Computing Holder constants for beta = {beta}...")

        for i in range(actual_n_points):
            curr_y = selected_y[i:i+1]
            curr_x = selected_x[i:i+1]

            # Generate perturbations
            noise = torch.randn(n_perturb, curr_x.shape[1], device=device, generator=holder_generator) * noise_std
            x_perturbed = curr_x.repeat(n_perturb, 1) + noise
            y_repeated = curr_y.repeat(n_perturb, 1)
        
            # Denominator:
            # ||x' - x||_2^s
            norm_noise = torch.norm(noise, p=2, dim=1)
            norm_noise = torch.clamp(norm_noise, min=1e-8)
            denominator = torch.pow(norm_noise, s)

            current_max_ratio = 0.0

            for alpha in multi_indices:
                # Compute D_x^alpha f(y, x)
                D_alpha_f_x = compute_mixed_derivative_yx(self.model, curr_y, curr_x, alpha)

                # Compute D_x^alpha f(y, x')
                D_alpha_f_x_perturbed = compute_mixed_derivative_yx(self.model, y_repeated, x_perturbed, alpha)

                # Numerator:
                # |D^alpha f(y, x') - D^alpha f(y, x)|
                diff_f = torch.abs(D_alpha_f_x_perturbed - D_alpha_f_x).squeeze()

                # Holder ratio:
                ratios = diff_f / denominator
                local_holder = torch.max(ratios).item()

                if local_holder > current_max_ratio:
                    current_max_ratio = local_holder

            if current_max_ratio > holder_constant:
                holder_constant = current_max_ratio

        return {f'holder_beta_{beta}': holder_constant}
    
    
    # Function for network training using early stopping and learning rate decaying method
    def train_scheduler(self, train_loader, val_loader, test_loader, lr_milestones, save_net_ind=True):
        """
        :param train_loader: The dataloader instance for the training data with a batch size setup;
        :param lr_milestones: The epoch points where the learning rate decays;
        :param val_loader: The dataloader instance for the validation data without a batch size setup;
        :param save_net_ind: The indicator to determine whether to save the output network;
        :return: The estimated mutual information based on training data;
        """
        
        best_val_loss = None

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
            
            scheduler.step()
            
            # Save the best validation model
            if best_val_loss is None or current_val_loss <= best_val_loss:
                best_val_loss = current_val_loss
                n_iter = 0
                if save_net_ind:
                    save_checkpoint({
                        'state_dict': self.model.state_dict(),
                        'optimizer': self.optimizer.state_dict(),
                    }, is_best=True, best_model_filename=self.best_model_name)
            else:
                n_iter += 1

            if n_iter >= self.args.patience:
                print("Early stopping at Epoch:", epoch_counter)
                break

        # Final evaluation
        try:
            checkpoint = torch.load(self.best_model_name)
            self.model.load_state_dict(checkpoint['state_dict'])
            # print("Loaded best model for final testing.")
        except Exception as e:
            print(f"Warning: Could not load best model ({e}). Using last epoch model.")

        
        # 4. Compute the Holder smoothness constant
        # The vaules of beta: [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0]
        beta = 1.0  
        holder_seed = getattr(self.args, "current_seed", 2026) + 777777
        holder_dict = self.compute_holder_constants(
            test_loader, 
            beta=beta,
            n_points=1000, 
            n_perturb=1000, 
            noise_std=0.1,
            seed=holder_seed
        )
        
        lip_val = holder_dict.get(f'holder_beta_{beta}', 0.0)
       
        return holder_dict


