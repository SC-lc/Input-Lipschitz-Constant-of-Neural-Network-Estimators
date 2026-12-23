# -*- coding: utf-8 -*-
# @Time    : 5/4/2024 5:16 PM
# @Author  : SimonZHENG
# @Email   : simizheng4-c@my.cityu.edu.hk
# @File    : simulated_data_generating_utils.py
# @Software: PyCharm
"""
This Python script contains the data generating functions for all simulation models.
"""
import torch
import numpy as np
import math
import openturns as ot
from scipy.stats import norm
from torch.utils.data import Dataset




# Function to generate truncated normal covriate data and errors for conditional
# density estimation in simulations
def cde_data_sampling(n, p, trunc_low, trunc_up):
    """
    :param n: The sample size of the generated data;
    :param p: The dimensions of X;
    :param trunc_low: The truncation lower bound of the truncated normal distribution;
    :param trunc_up: The truncation upper bound of the truncated normal distribution;
    :return: data--The truncated normal data; dis_std--the standard deviation of the
    truncated normal distribution;
    """
    data = np.zeros((n, p))
    mar_x_dis = ot.TruncatedNormal(0, 1, trunc_low, trunc_up)

    for i in range(p):
        sample = mar_x_dis.getSample(n)
        sample = torch.tensor(sample).numpy().squeeze()
        data[:, i] = sample
    a = (trunc_up*norm.pdf(trunc_up)-trunc_low*norm.pdf(trunc_low))/(norm.cdf(trunc_up)-norm.pdf(trunc_low))
    b = ((norm.pdf(trunc_up)-norm.pdf(trunc_low))/(norm.cdf(trunc_up)-norm.pdf(trunc_low)))**2
    dis_std = math.sqrt(1-a-b)
    return data, dis_std


# Function to generate data for conditional density estimation in simulations
def cde_sim_datasets(n, model_type):
    """
    :param n: The sample size of the generated data;
    :param model_type: The simulation model type, taking value 1, 2 or 3;
    :return: y--The response data; x--The covriate data; cond_mean--The true conditional
    mean of y given x; cond_std--The true conditional deviation of y given x; All are in
    numpy array format;
    """
    x = None
    y = None
    cond_mean = None
    cond_std = None
    trunc_low, trunc_up = -2.5, 2.5
    if model_type == 1:
        sigma = 1
        x, _ = cde_data_sampling(n, 1, trunc_low, trunc_up)
        eps, dis_std = cde_data_sampling(n, 1, trunc_low, trunc_up)
        y = x**2 + sigma * eps
        cond_mean = x**2
        cond_std = dis_std*np.ones((n,1))
    elif model_type == 2:
        sigma = 1
        x_dim = 5
        x, _ = cde_data_sampling(n, x_dim, trunc_low, trunc_up)
        eps, dis_std = cde_data_sampling(n, 1, trunc_low, trunc_up)
        y = (x[:, 0]**2 + np.exp((x[:, 1]+x[:, 2])/3) + np.sin(x[:, 3] + x[:, 4])).reshape((-1, 1)) + sigma * eps
        cond_mean = (x[:, 0]**2 + np.exp((x[:, 1]+x[:, 2])/3) + np.sin(x[:, 3] + x[:, 4])).reshape((-1, 1))
        cond_std = dis_std*np.ones((n,1))
    elif model_type == 3:
        x_dim = 10
        x, _ = cde_data_sampling(n, x_dim, trunc_low, trunc_up)
        eps, dis_std = cde_data_sampling(n, 1, trunc_low, trunc_up)
        y = (x[:, 0]**2 + np.exp((x[:, 1]+x[:, 2])/3) + x[:, 3] - x[:, 4]).reshape((-1, 1)) + \
            (1/2 + x[:, 1]**2/2 + x[:, 4]/2).reshape((-1, 1)) * eps
        cond_mean = (x[:, 0]**2 + np.exp((x[:, 1]+x[:, 2])/3) + x[:, 3] - x[:, 4]).reshape((-1, 1))
        cond_std = dis_std*np.abs((1/2 + x[:, 1]**2/2 + x[:, 4]/2).reshape((-1, 1)))
    x = x.astype(np.float32)
    y = y.astype(np.float32)
    cond_mean = cond_mean.astype(np.float32)
    cond_std = cond_std.astype(np.float32)
    return y, x, cond_mean, cond_std


