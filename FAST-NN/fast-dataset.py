import numpy as np
import torch
from torch.utils.data import DataLoader
import random
import time
from colorama import init, Fore
import matplotlib.pyplot as plt
import pandas as pd

from data.fredmd_data import fred_md_data
from fast_nn_estimator_lip import NNEstimator
from data.fast_data import RegressionDataset
from stat_methods import FARM, Lasso, PCR
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, RobustScaler

init(autoreset=True)

seed = 4869
np.random.seed(seed)
torch.manual_seed(seed)
random.seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(seed)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(device)
print(f"Using {device} device")
if device == "cuda":
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# Load the FRED-MD dataset
corpus = fred_md_data('data/FRED-MD/transformed_modern.csv', pred_index=87)
n_total = corpus.valid_n
print(f"Total valid data points: {n_total}")

# Define the prediction target and the experimental configuration
pred_idx = 87  # Candidate target indices include [88, 87, 28]
n_repeats = 30  # Number of repeated experiments
window_size = 200

def get_index_array(l, r):
    """Construct an inclusive index array from l to r."""
    return list(range(l, r + 1))

def split_x_y(data_corpus, idx):
    """
    Safely split the dataset into covariates X and response y while
    performing basic numerical stability checks.
    """
    data = np.array(data_corpus, dtype=np.float64)
    
    if np.any(np.isnan(data)) or np.any(np.isinf(data)):
        print("Warning: NaN or Inf values detected in the data. Cleaning is applied.")
        data = np.nan_to_num(data, nan=0.0, posinf=1e6, neginf=-1e6)

    x = np.concatenate([data_corpus[:, :idx], data_corpus[:, idx + 1:]], axis=1)
    y = data_corpus[:, idx]
    return x, y


def check_data_quality(X, name="data"):
    """
    Report basic data-quality diagnostics, including shape, missing values,
    infinite values, value range, and the condition number.
    """
    print(f"{name} - shape: {X.shape}")
    print(f"{name} - number of NaNs: {np.sum(np.isnan(X))}")
    print(f"{name} - number of Infs: {np.sum(np.isinf(X))}")
    print(f"{name} - value range: [{np.min(X):.3f}, {np.max(X):.3f}]")
    
    if len(X) > 0:
        cond_num = np.linalg.cond(X)
        print(f"{name} - condition number: {cond_num:.3e}")
        if cond_num > 1e12:
            print("Warning: the condition number is extremely large and may induce numerical instability.")



# Initialize the collection of models to be evaluated
model_names = ['FAST']  

n_samples_range = [10, 12, 15, 18, 21, 26, 31, 37, 45, 55, 66, 80, 96, 116, 140]


def joint_train():
    """
    Conduct repeated experiments across a range of sample sizes, fit the FAST
    neural estimator, and record the resulting training error, test error,
    and Lipschitz constant.
    """
    colors = [Fore.RED, Fore.YELLOW, Fore.BLUE, Fore.GREEN, Fore.CYAN]
    model_color = {}
    for i, name in enumerate(model_names):
        model_color[name] = colors[i]
    
    for repeat in range(1, 30, 1):
        print(f"=== Repeat {repeat + 1}/{n_repeats} ===")
 
        start_idx = np.random.randint(0, 3)
        finish_idx = n_total - 1

        if finish_idx >= len(corpus.data):
            finish_idx = len(corpus.data) - 1

        np.random.seed(repeat)  

        for n_samples in n_samples_range:
            print(f"Processing sample size: {n_samples}")

            train, valid, test, _, _ = corpus.get_split_data(
                get_index_array(start_idx, start_idx + window_size - 1),
                get_index_array(start_idx + window_size, finish_idx), 
                split_ratio=0.7)   
            print(f"Training-set size: {len(train)}")
           
            if hasattr(train, 'iloc'): 
                train = train.values
                valid = valid.values
                test = test.values
                

            if n_samples < len(train):
                train_indices = np.random.choice(len(train), n_samples, replace=False)
                train = train[train_indices]

            # Robust scaling is adopted to mitigate the effect of outliers
            scaler = RobustScaler(quantile_range=(25,75))
            train_scaled = scaler.fit_transform(train)
            valid_scaled = scaler.transform(valid)
            test_scaled = scaler.transform(test)

            # Add a very small perturbation to improve numerical stability
            noise_level = 1e-8
            train_scaled += np.random.normal(0, noise_level, train_scaled.shape)

            # Inspect data quality after preprocessing
            check_data_quality(train_scaled, "Training data")
                
            # Split the data into features and response
            train_x, train_y = split_x_y(train_scaled, pred_idx)
            valid_x, valid_y = split_x_y(valid_scaled, pred_idx)  
            test_x, test_y = split_x_y(test_scaled, pred_idx)

            check_data_quality(train_x, "Feature matrix")

            train_perf = {}
            test_perf = {}
            lip = {}

            # Fit and evaluate each model under consideration
            for model_name in model_names:
                print(f"{Fore.BLUE}Training {model_name} with {n_samples} samples...")
                
                try:
                    if model_name == 'FAST':
                        model = NNEstimator(r_bar=4, device=device)
                        start_time = time.time()
                        pred = model.fit_and_predict(
                            train_x.astype(np.float32), 
                            train_y.astype(np.float32), 
                            valid_x.astype(np.float32), 
                            valid_y.astype(np.float32), 
                            test_x.astype(np.float32)
                        )
                        training_time = time.time() - start_time
                    
                        train_pred = model.fit_and_predict(
                            train_x.astype(np.float32), 
                            train_y.astype(np.float32), 
                            valid_x.astype(np.float32), 
                            valid_y.astype(np.float32), 
                            train_x.astype(np.float32)
                        )
                        lipschitz = model.lipschitz_constant()
                        train_error = np.mean((train_pred - train_y) ** 2)
                        test_error = np.mean((pred - test_y) ** 2)

                    train_perf[model_name] = train_error
                    test_perf[model_name] = test_error
                    lip[model_name] = lipschitz

                    print(model_color[model_name] + f"Model [{model_name}]: "
												f"train loss = {train_error}, "
												f"test loss = {test_error}, "
                                                f"Lipschitz = {lipschitz}")
                        
                except Exception as e:
                    print(f"{Fore.RED}Error training {model_name}: {e}")
                    train_perf[model_name] = np.nan
                    test_perf[model_name] = np.nan
                    lip[model_name] = np.nan

            # Save the results
            results = np.zeros((len(model_names), 3))
            for i, name in enumerate(model_names):
                results[i, 0] = train_perf[name]
                results[i, 1] = test_perf[name]
                results[i, 2] = lip[model_name]
                # print(np.shape(results))
            
            df = pd.DataFrame(results, columns=['train_error', 'test_error', 'lipschitz'])
           
            
            filename = f"perf/fast-dataset-87/n{n_samples}repeat{repeat + 1}pred-idx{pred_idx}.csv"
            df.to_csv(filename, index=False)
            print(f"{Fore.GREEN}Saved results to {filename}")
    
    return "Training completed"


joint_train()          

