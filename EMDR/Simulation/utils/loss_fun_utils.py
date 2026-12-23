# -*- coding: utf-8 -*-
# @Time    : 1/4/2024 9:45 PM
# @Author  : SimonZHENG
# @Email   : simizheng4-c@my.cityu.edu.hk
# @File    : loss_fun_utils.py
# @Software: PyCharm
"""
This Python script contains different loss functions for different estimators.
"""
import math
import torch


# The proposed Bregman-divergence-based loss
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


# MINE loss
def mine_loss(t, t_marg):
    """
    :param t: The network function outputs using samples from the joint distribution p_XY;
    :param t_marg: The network function outputs using samples from the product distribution p_Xp_Y;
    :return: The loss function value;
    """
    second_term = torch.logsumexp(t_marg, 0) - math.log(t_marg.shape[0])
    return -t.mean() + second_term


# NWJ loss
def nwj_loss(t, t_marg):
    """
    :param t: The network function outputs using samples from the joint distribution p_XY;
    :param t_marg: The network function outputs using samples from the product distribution p_Xp_Y;
    :return: The loss function value;
    """
    return -t.mean() + torch.exp(t_marg - 1).mean()


# SMILE loss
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
