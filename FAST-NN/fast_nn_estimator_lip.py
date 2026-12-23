from models.fast_nn import *
from models.far_nn import *
from data.fast_data import *
import torch
import numpy as np
from colorama import init, Fore
from scipy.sparse.linalg import eigsh as largest_eigsh
from models.fast_nn import FactorAugmentedSparseThroughputNN
from models.far_nn import RegressionNN
from torch.utils.data import DataLoader
from utils import *


def calculate_predefined_matrix(unlabelled_x, r_bar):
	"""Construct the diversified projection and reconstruction matrices"""

	p = np.shape(unlabelled_x)[1]
	cov_mat = np.matmul(np.transpose(unlabelled_x), unlabelled_x)
	eigen_values, eigen_vectors = largest_eigsh(cov_mat, r_bar, which='LM')
	dp_matrix = eigen_vectors / np.sqrt(p)
	estimate_f = np.matmul(unlabelled_x, dp_matrix)
	cov_f_mat = np.matmul(np.transpose(estimate_f), estimate_f)
	cov_fx_mat = np.matmul(np.transpose(estimate_f), unlabelled_x)
	rs_matrix = np.matmul(np.linalg.pinv(cov_f_mat), cov_fx_mat)
	return dp_matrix, rs_matrix


def train_loop(data_loader, model, loss_fn, optimizer, reg_lambda, reg_tau):
	loss_rec = {'l2_loss': 0.0}
	if reg_tau is not None:
		loss_rec['reg_loss'] = 0.0
	for batch, (x, y) in enumerate(data_loader):
		
		x = x.to(model.device)
		y = y.to(model.device)
		pred = model(x, is_training=True)
		loss = loss_fn(pred, y)
		loss_rec['l2_loss'] += loss.item()
		if reg_tau is not None:
			reg_loss = model.regularization_loss(reg_tau, True)
			loss_rec['reg_loss'] += reg_lambda * reg_loss
			loss += reg_lambda * reg_loss

		optimizer.zero_grad()
		loss.backward()
		optimizer.step()
	loss_rec['l2_loss'] /= len(data_loader)
	if reg_tau is not None:
		loss_rec['reg_loss'] /= len(data_loader)
	return loss_rec


def test_loop(data_loader, model, loss_fn, reg_lambda, reg_tau):
	loss_sum = 0
	with torch.no_grad():
		for x, y in data_loader:
			
			x = x.to(model.device)
			y = y.to(model.device)
			pred = model(x, is_training=False)
			loss_sum += loss_fn(pred, y).item()
	loss_rec = {'l2_loss': loss_sum / len(data_loader)}
	if reg_tau is not None:
		loss_rec['reg_loss'] = reg_lambda * model.regularization_loss(reg_tau, True)
	return loss_rec


class NNEstimator:
	def __init__(self, r_bar=4, device=None):
		self.model = True
		self.r_bar = r_bar
		self.learning_rate = 1e-3
		self.num_epoch = 100
		self.model_color = Fore.YELLOW
		self.depth = 3
		self.width = 32
		self.hp_tau = 1e-1
		self.n_ensemble = 1
		self.p = None
		self.choice_lambda = [0.5, 0.2, 0.1, 0.05, 0.02, 0.01,
							  0.005, 0.002, 0.001, 0.0005, 0.0002, 0.0001]
		self.dp_matrix = None
		self.rs_matrix = None
		self.choice_large_lambda = [0.2, 0.5, 1]
		self.choice_small_lambda = [0.001, 0.0005, 0.0002, 0.0001]
		
		self.device = device if device else ("cuda" if torch.cuda.is_available() else "cpu")
		print(f"NNEstimator using device: {self.device}")

		self.best_model = None

	def lipschitz_constant(self):
		"""
		Estimate a global Lipschitz constant for the trained neural estimator
		by taking the product of the spectral norms of its linear layers.

		Returns
		-------
		float
		    An upper-bound estimate of the model Lipschitz constant.
		"""
		if self.best_model is None:
			print("Warning: no trained model is available, so the Lipschitz constant cannot be computed.")
			return np.nan
		
		try:
			self.best_model.eval()
            
            # Collect all linear (fully connected) layers in the trained network.
			linear_layers = []
			for module in self.best_model.modules():
				if isinstance(module, nn.Linear):
					linear_layers.append(module)
					
			if not linear_layers:
				print("Warning: no linear layers were found in the model.")
				return np.nan
            
            # Compute the spectral norm of each linear layer.
			spectral_norms = []
			for layer in linear_layers:
				W = layer.weight.data
                
				if min(W.shape) <= 1000:
					U, S, V = torch.svd(W)
					spectral_norm = torch.max(S).item()
				else:
					spectral_norm = self.power_iteration_spectral_norm(W).item()
					
				spectral_norms.append(spectral_norm)
				print(f"Layer {len(spectral_norms)} spectral norm: {spectral_norm:.6f}")
            
			lipschitz = np.prod(spectral_norms)
			
			print(f"Estimated Lipschitz constant: {lipschitz:.6f}")
			return lipschitz
		
		except Exception as e:
			print(f"An error occurred while computing the Lipschitz constant: {e}")
			return np.nan



	def single_fit_and_predict(self, train_data_loader, valid_data_loader, test_x, reg_lambda):
		"""Train a single model instance under a fixed regularization level and
		return the best validation loss together with the associated test predictions"""

		device = self.device
		nn_model = FactorAugmentedSparseThroughputNN(
			p=self.p, r_bar=self.r_bar, depth=self.depth,
			width=self.width, sparsity=self.r_bar,
			dp_mat=self.dp_matrix, rs_mat=self.rs_matrix
		).to(device)

		nn_model.device = device
		
		anneal_rate = (self.hp_tau * 10 - self.hp_tau) / self.num_epoch
		anneal_tau = self.hp_tau * 10

		mse_loss = nn.MSELoss()
		optimizer = torch.optim.Adam(nn_model.parameters(), lr=self.learning_rate)
		scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)

		cur_valid = 1e9
		last_update = 1e9
		best_test_y = None
		best_model_state = None

		train_losses_history = []
		valid_losses_history = []
		
		
		for epoch in range(self.num_epoch):
			anneal_tau -= anneal_rate
			train_losses = train_loop(train_data_loader, nn_model, mse_loss, optimizer, reg_lambda, anneal_tau)
			scheduler.step()
			valid_losses = test_loop(valid_data_loader, nn_model, mse_loss, reg_lambda, anneal_tau)

			train_losses_history.append(train_losses['l2_loss'])
			valid_losses_history.append(valid_losses['l2_loss'])

			if (valid_losses['l2_loss'] < cur_valid and 
	            np.isfinite(valid_losses['l2_loss']) and 
				valid_losses['l2_loss'] > 0):
				cur_valid = valid_losses['l2_loss']
				# print(type(cur_valid))
				last_update = epoch
				with torch.no_grad():
					test_x_tensor = torch.tensor(test_x, dtype=torch.float32).to(device)
					best_test_y = nn_model(test_x_tensor).cpu().detach().numpy()  # 多维数组
					# Store the state of the model achieving the best validation performance.
					best_model_state = {k: v.cpu().clone() for k, v in nn_model.state_dict().items()}
					# print(type(best_test_y))

		# Compute the Lipschitz constant on the best model.
		if best_model_state is not None:
			self.best_model = FactorAugmentedSparseThroughputNN(
                p=self.p, r_bar=self.r_bar, depth=self.depth,
                width=self.width, sparsity=self.r_bar,
                dp_mat=self.dp_matrix, rs_mat=self.rs_matrix
            ).to(device)
			self.best_model.load_state_dict(best_model_state)
			self.best_model.eval()
					
		
		# Release cached GPU memory when CUDA is used.
		if device == "cuda":
			torch.cuda.empty_cache()
			
		return cur_valid, best_test_y
        
        
	def model_fit_and_predict(self, x, y, valid_x, valid_y, test_x, candidate_lambda):
		"""Select the regularization level"""

		dp_matrix, rs_matrix = calculate_predefined_matrix(x, self.r_bar)
		self.p = np.shape(x)[1]
		self.dp_matrix, self.rs_matrix = dp_matrix, rs_matrix
		y_ex = np.reshape(y, (np.shape(y)[0], 1))
		valid_y_ex = np.reshape(valid_y, (np.shape(valid_y)[0], 1))

		torch_train = RegressionDataset(x, y_ex)
		train_data_loader = DataLoader(torch_train, batch_size=np.shape(x)[0] // 4)
		torch_valid = RegressionDataset(valid_x, valid_y_ex)
		valid_data_loader = DataLoader(torch_valid, batch_size=np.shape(valid_x)[0])

		best_valid = 1e9
		best_lambda = None
		test_y = None
		
		for reg_lambda in candidate_lambda:
			valid_error = 0.0
			y_pred = 0.0
			for t in range(self.n_ensemble):
				valid_error_, y_pred_ = self.single_fit_and_predict(
					train_data_loader, valid_data_loader, test_x, reg_lambda
				)
				valid_error += valid_error_
				y_pred += y_pred_
				
			valid_error /= self.n_ensemble
			y_pred /= self.n_ensemble

			if best_valid > valid_error:
				best_valid = valid_error
				best_lambda = reg_lambda
				test_y = y_pred
				# print(type(test_y))
				
		return best_valid, best_lambda, test_y

	def fit_and_predict(self, x, y, valid_x, valid_y, test_x):
		"""Fit the estimator and return one-dimensional test predictions"""

		best_valid, best_lambda, test_y = self.model_fit_and_predict(
			x, y, valid_x, valid_y, test_x, self.choice_lambda
		)
		test_y = np.reshape(test_y, (np.shape(test_y)[0],))
		# print(type(test_y))
		return test_y