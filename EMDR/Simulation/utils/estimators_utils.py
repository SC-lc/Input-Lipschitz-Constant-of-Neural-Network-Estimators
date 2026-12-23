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
from torch.optim.lr_scheduler import MultiStepLR


# This class contains the training procedure for each among our proposed method,
# the MINE, NWJ, and SMILE methods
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
        Compute a sparse Lipschitz upper bound for the network estimator with respect to its input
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

            elif isinstance(module, (nn.ReLU, nn.LeakyReLU, nn.ELU)):
                # The Lipschitz constant of the ReLU activation function
                lipschitz_product *= 1.0

            elif isinstance(module, (nn.Sigmoid, nn.Tanh)):
                # Tanh L=1, Sigmoid L=0.25
                if isinstance(module, nn.Sigmoid):
                    lipschitz_product *= 0.25
                else:
                    lipschitz_product *= 1.0

        return lipschitz_product

    # Function for network training using early stopping and learning rate decaying method
    def train_scheduler(self, train_loader, val_loader, test_loader, lr_milestones, save_net_ind=True):
        """
        :param train_loader: The dataloader instance for the training data with a batch size setup;
        :param lr_milestones: The epoch points where the learning rate decays;
        :param val_loader: The dataloader instance for the validation data without a batch size setup;
        :param save_net_ind: The indicator to determine whether to save the output network;
        :return: The estimated mutual information based on training data;
        """
        best_score = None
        best_lip = 0.0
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

            scheduler.step()

            # Initialize the best_val_loss
            if best_val_loss is None:
                best_val_loss = current_val_loss
                if save_net_ind:
                    save_checkpoint({
                        'state_dict': self.model.state_dict(),
                        'optimizer': self.optimizer.state_dict(),
                    }, is_best=True, best_model_filename=self.best_model_name)

            if current_val_loss <= best_val_loss:
                best_val_loss = current_val_loss
                n_iter = 0

                if (epoch_counter >= 10) & save_net_ind:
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
        # A. Load the best model
        try:
            checkpoint = torch.load(self.best_model_name)
            self.model.load_state_dict(checkpoint['state_dict'])
            # print("Loaded best model for final testing.")
        except Exception as e:
            print(f"Warning: Could not load best model ({e}). Using last epoch model.")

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

        # D. Compute the Lipschitz constant
        final_lip = self.compute_lipschitz_constant()

        print(
            f"Final Results -> Train Error (Avg): {final_train_error:.4f}, Test Error: {final_test_error:.4f}, Lipschitz: {final_lip:.4f}")

        return final_train_error, final_test_error, final_lip


