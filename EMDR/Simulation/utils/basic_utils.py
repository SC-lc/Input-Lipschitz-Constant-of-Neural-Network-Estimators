# -*- coding: utf-8 -*-
# @Time    : 1/4/2024 3:31 PM
# @Author  : SimonZHENG
# @Email   : simizheng4-c@my.cityu.edu.hk
# @File    : basic_utils.py
# @Software: PyCharm
"""
This Python script contains some basic functions used for the implementation
and evaluation.
"""
import numpy as np
import os
import yaml
import time
import random
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms


# Function to save the output network into a target file
def save_checkpoint(state, is_best, best_model_filename='model_best.pth.tar'):
    """
    :param state: The current network parameters;
    :param is_best: Logical, state = TRUE means that the current network parameters
                    are the best ones up to present in some sense;
    :param best_model_filename: The name of the file to save the best network parameters;
    :return: NULL;
    """
    if is_best:
        torch.save(state, best_model_filename)


# Function to set the random seed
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


# Function to save the configuration into a target file
def save_config_file(config_logging_folder, args, config_file_name='config.yml'):
    """
    :param config_logging_folder: The customized path to save the configuration file;
    :param args: The used-specific configurations;
    :param config_file_name: The customized name of the file to save the configuration;
    :return: NULL;
    """
    if not os.path.exists(config_logging_folder):
        os.makedirs(config_logging_folder)
    with open(os.path.join(config_logging_folder, config_file_name), 'w') as outfile:
        "config.yml is the name of the file to save the configuration file"
        yaml.dump(args, outfile, default_flow_style=False)


# Class to record multiple running times
class Timer:
    def __init__(self):
        self.times = []
        self.tik = None
        self.start()

    # Start the timer
    def start(self):
        self.tik = time.time()

    # Stop the timer and record the time in a list
    def stop(self):
        self.times.append(time.time() - self.tik)
        return self.times[-1]

    # Return the average time
    def avg(self):
        return sum(self.times) / len(self.times)

    # Return the sum of time
    def sum(self):
        return sum(self.times)

    # Return the accumulated time
    def cumsum(self):
        return np.array(self.times).cumsum().tolist()


# Function to initialize the neural network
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


# Function to permute the data
def mar_random_permute(batch_data):
    """
    :param batch_data: The batch data in torch tensor format;
    :return: The permuted data for the inputted batch data;
    """
    perm_batch_data = batch_data[torch.randperm(batch_data.shape[0])]
    return perm_batch_data


# Function to permute the data with a fixed random seed
def mar_random_permute_seed(batch_data, rand_seed):
    """
    :param batch_data: The batch data in torch tensor format;
    :param rand_seed: The used random seed for reproducibility;
    :return: The permuted data for the inputted batch data;
    """
    setup_seed(rand_seed, False)
    perm_batch_data = batch_data[torch.randperm(batch_data.shape[0])]
    return perm_batch_data


# Network Construction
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


# Class to define the fully connected feedforward neural networks with output clipping
class BasicTFNN(nn.Module):
    def __init__(self, x_dim, y_dim, width_vec: list = None, trunc_level: float = 100):
        """
        :param x_dim: The dimension of X;
        :param y_dim: The dimension of Y;
        :param width_vec: The number of units for each hidden layer;
        :param trunc_level: The clipping level;
        """
        super(BasicTFNN, self).__init__()
        self.x_dim = x_dim
        self.y_dim = y_dim
        self.width_vec = width_vec
        self.trunc_level = trunc_level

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
        return torch.clamp(self.net(x, y), -self.trunc_level, self.trunc_level)


# Class to define the fully connected feedforward neural networks with a dropout implementation.
class FNNwithDropout(nn.Module):
    def __init__(self, x_dim, y_dim, width_vec: list = None):
        """
        :param x_dim: The dimension of X;
        :param y_dim: The dimension of Y;
        :param width_vec: The number of units for each hidden layer;
        """
        super(FNNwithDropout, self).__init__()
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
                    nn.ReLU(), nn.Dropout(p=0.3)))

        net_list = nn.Sequential(*modules, nn.Linear(width_vec[-1], 1))

        self.net = CustomSequential(ConcatLayer(), *net_list)

    def forward(self, x, y):
        return self.net(x, y)


# Function to calculate the rooted mean squared error
def accuracy_eval(est, true_val):
    """
    :param est: The estimated values in numpy array format;
    :param true_val: The true values in numpy array format;
    :return: The rooted mean squared error between the estimated values
             and true values;
    """
    mse_est = np.sqrt(np.mean((est - true_val) ** 2))
    return mse_est


# Class to construct the CNN-based neural networks for image mutual density ratio learning
class ImageMdr(nn.Module):
    def __init__(self, p_dropout=0.4, init_in_dim=64*64*3):
        super(ImageMdr, self).__init__()
        self.init_in_dim = init_in_dim
        self.p_dropout = p_dropout

        self.ConcatLayer = ConcatLayer()

        self.fc1 = nn.Sequential(
                    nn.Linear(self.init_in_dim, 4096),
                    nn.GroupNorm(8, 4096),
                    nn.ReLU(inplace=True),
                    nn.Dropout(self.p_dropout)
                )

        self.convs = nn.Sequential(
                    # conv1
                    nn.Conv2d(4, 4, kernel_size=4, stride=2, padding=1),  # h=h/2; 4*16*16=1024
                    nn.GroupNorm(2, 4),
                    nn.ReLU(),
                    # conv2
                    nn.Conv2d(4, 8, kernel_size=4, stride=2, padding=1),  # h=h/2; 8*8*8=512
                    nn.GroupNorm(2, 8),
                    nn.ReLU(),
                    # conv3
                    nn.Conv2d(8, 16, kernel_size=4, stride=2, padding=1),  # h=h/2; 16*4*4=256
                    nn.GroupNorm(2, 16),
                    nn.ReLU(),
                    # conv4
                    nn.Conv2d(16, 32, kernel_size=4, stride=2, padding=1),  # h=h/2; 32*2*2=128
                    nn.GroupNorm(2, 32),
                    nn.ReLU(),
                )

        self.fc2 = nn.Linear(128, 1)

    def forward(self, x, y):
        out = self.ConcatLayer(x,y)
        out = self.fc1(out)
        out = out.view(out.size(0), 4, 32, 32)  # 32*32*4=4096
        out = self.convs(out)
        out = out.view(out.size(0), -1)
        out = self.fc2(out)
        return out


# Function to cut the image into two sub-pictures
def cut_image(image):
    """
    :param image: The image to be cut into two parts;
    :return: The sub-images in the top and bottom regions of the original image.
    """
    width, height = image.size
    top_img = image.crop((0, 0, width, height // 2))
    bottom_img = image.crop((0, height // 2, width, height))
    return top_img, bottom_img


# Function to cut each image in a batch into two sub-pictures
# and return two batches of sub-pictures
def cut_image_batch(image_batch):
    """
    :param image_batch: The batch of images to be cut into two parts;
    :return: The sub-image batches in the top and bottom regions of the original image batch.
    """
    top_img_data = None
    bottom_img_data = None
    for i in range(image_batch.shape[0]):
        img = image_batch[i,]
        img = transforms.ToPILImage()(img)
        top_img, bottom_img = cut_image(img)
        if top_img_data is None:
            top_img_data = transforms.ToTensor()(top_img).view(1, -1)
        else:
            top_img_data = torch.cat((top_img_data, transforms.ToTensor()(top_img).view(1, -1)), dim=0)

        if bottom_img_data is None:
            bottom_img_data = transforms.ToTensor()(bottom_img).view(1, -1)
        else:
            bottom_img_data = torch.cat((bottom_img_data, transforms.ToTensor()(bottom_img).view(1, -1)),
                                        dim=0)
    return top_img_data, bottom_img_data


# Function to concatenate two images
def concatenate_images(img1, img2):
    """
    :param img1: The image to be put the top region;
    :param img2: The image to be put the bottom region;
    :return: The concatenated image.
    """
    new_img = Image.new('RGB', (img1.width, img1.height + img2.height))
    new_img.paste(img1, (0, 0))
    new_img.paste(img2, (0, img1.height))
    return new_img


# Define the neural network architecture for regression modeling
class RegressionNet(nn.Module):
    def __init__(self, input_dim, width_vec: list = None):
        """
        :param input_dim: The dimension of X;
        :param width_vec: The number of units for each hidden layer;
        """
        super(RegressionNet, self).__init__()
        self.x_dim = input_dim
        self.width_vec = width_vec

        modules = []
        if width_vec is None:
            width_vec = [input_dim, 16, 8]

        # Network
        for i in range(len(width_vec) - 1):
            modules.append(
                nn.Sequential(
                    nn.Linear(width_vec[i], width_vec[i + 1]),
                    nn.ReLU()))

        self.net = nn.Sequential(*modules, nn.Linear(width_vec[-1], 1))

    def forward(self, x):
        return self.net(x)