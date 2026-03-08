"""Utility functions for hierarchical communication algorithm."""

import torch
import torch.nn as nn
import numpy as np
from typing import Tuple


def init(module, weight_init, bias_init, gain=1):
    """Initialize module parameters."""
    weight_init(module.weight.data, gain=gain)
    bias_init(module.bias.data)
    return module


def get_shape_from_obs_space(obs_space):
    """Get shape from observation space."""
    if obs_space.__class__.__name__ == 'Box':
        obs_shape = obs_space.shape
    elif obs_space.__class__.__name__ == 'list':
        obs_shape = obs_space
    else:
        raise NotImplementedError
    return obs_shape


def get_shape_from_act_space(act_space):
    """Get shape from action space."""
    if act_space.__class__.__name__ == 'Discrete':
        act_shape = 1
    elif act_space.__class__.__name__ == 'Box':
        act_shape = act_space.shape[0]
    elif act_space.__class__.__name__ == "MultiDiscrete":
        act_shape = act_space.shape
    else:
        raise NotImplementedError
    return act_shape


def check(x):
    """Convert numpy array to torch tensor."""
    if isinstance(x, np.ndarray):
        return torch.from_numpy(x).float()
    elif isinstance(x, torch.Tensor):
        return x.float()
    else:
        return torch.tensor(x, dtype=torch.float32)


class MLPBase(nn.Module):
    """MLP base network for feature extraction."""
    
    def __init__(self, args, obs_shape, hidden_size=64):
        super().__init__()
        self._use_feature_normalization = getattr(args, 'use_feature_normalization', True)
        self._use_orthogonal = getattr(args, 'use_orthogonal', True)
        self._use_ReLU = getattr(args, 'use_ReLU', True)
        self._layer_N = getattr(args, 'layer_N', 1)
        
        if self._use_feature_normalization:
            self.feature_norm = nn.LayerNorm(obs_shape[0])
        
        active_func = nn.ReLU() if self._use_ReLU else nn.Tanh()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        gain = nn.init.calculate_gain(['tanh', 'relu'][self._use_ReLU])
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain=gain)
        
        layers = []
        input_dim = obs_shape[0]
        for i in range(self._layer_N):
            layers.append(init_(nn.Linear(input_dim, hidden_size)))
            layers.append(active_func)
            layers.append(nn.LayerNorm(hidden_size))
            input_dim = hidden_size
        
        self.mlp = nn.Sequential(*layers)
        
    def forward(self, x):
        if self._use_feature_normalization:
            x = self.feature_norm(x)
        return self.mlp(x)


class RNNLayer(nn.Module):
    """GRU RNN layer for temporal information."""
    
    def __init__(self, inputs_dim, outputs_dim, recurrent_N, use_orthogonal=True):
        super().__init__()
        self._recurrent_N = recurrent_N
        self.rnn = nn.GRU(inputs_dim, outputs_dim, recurrent_N)
        
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        for name, param in self.rnn.named_parameters():
            if 'bias' in name:
                nn.init.constant_(param, 0)
            elif 'weight' in name:
                init_method(param)
    
    def forward(self, x, hxs, masks):
        """
        Args:
            x: [batch, seq_len, input_dim]
            hxs: [num_layers, batch, hidden_dim]
            masks: [batch, seq_len, 1]
        """
        if x.size(0) == hxs.size(1):
            # Training mode
            x, hxs = self.rnn(x.unsqueeze(0), hxs)
            x = x.squeeze(0)
        else:
            # Inference mode (sequential)
            N = x.size(0)
            T = x.size(1)
            x = x.view(T, N, x.size(2))
            
            has_zeros = ((masks[1:] == 0.0).any(dim=-1).any(dim=-1).nonzero(as_tuple=False).squeeze().cpu())
            
            if has_zeros.dim() == 0:
                has_zeros = [has_zeros.item() + 1]
            else:
                has_zeros = (has_zeros + 1).tolist()
            
            has_zeros = [0] + has_zeros + [T]
            
            outputs = []
            for i in range(len(has_zeros) - 1):
                start_idx = has_zeros[i]
                end_idx = has_zeros[i + 1]
                temp = x[start_idx:end_idx]
                rnn_out, hxs = self.rnn(temp, hxs)
                outputs.append(rnn_out)
            
            x = torch.cat(outputs, dim=0)
            x = x.view(N, T, -1)
        
        return x, hxs


class PopArt(nn.Module):
    """PopArt normalization for value function."""
    
    def __init__(self, input_shape, output_shape, device=torch.device("cpu")):
        super().__init__()
        self.device = device
        self.beta = 0.0003
        self.eps = 1e-5
        
        self.input_shape = input_shape
        self.output_shape = output_shape
        
        self.mean = nn.Parameter(torch.zeros(output_shape, device=device), requires_grad=False)
        self.mean_sq = nn.Parameter(torch.zeros(output_shape, device=device), requires_grad=False)
        self.debiasing_term = nn.Parameter(torch.zeros(1, device=device), requires_grad=False)
        
        self.weight = nn.Parameter(torch.ones(output_shape, device=device))
        self.bias = nn.Parameter(torch.zeros(output_shape, device=device))
        
        self._initialize()
    
    def _initialize(self):
        self.mean.data.zero_()
        self.mean_sq.data.zero_()
        self.debiasing_term.data.zero_()
    
    def forward(self, inputs):
        normalized_values = inputs - self.mean
        normalized_values = normalized_values / (torch.sqrt(self.mean_sq - self.mean ** 2) + self.eps)
        
        normalized_values = normalized_values * self.weight + self.bias
        
        return normalized_values
    
    def update(self, targets):
        with torch.no_grad():
            old_mean = self.mean.data.clone()
            old_std = torch.sqrt(self.mean_sq - self.mean ** 2 + self.eps)
            
            batch_mean = targets.mean(dim=0)
            batch_mean_sq = (targets ** 2).mean(dim=0)
            
            self.mean.data = (1 - self.beta) * self.mean.data + self.beta * batch_mean
            self.mean_sq.data = (1 - self.beta) * self.mean_sq.data + self.beta * batch_mean_sq
            
            new_std = torch.sqrt(self.mean_sq - self.mean ** 2 + self.eps)
            
            # Update weights and bias
            self.weight.data = self.weight.data * old_std / new_std
            self.bias.data = (old_std * self.bias.data + old_mean - self.mean.data) / new_std
    
    def denormalize(self, normalized_values):
        std = torch.sqrt(self.mean_sq - self.mean ** 2 + self.eps)
        return normalized_values * std + self.mean


def update_linear_schedule(optimizer, epoch, total_epochs, initial_lr):
    """Update learning rate with linear decay."""
    lr = initial_lr - (initial_lr * (epoch / float(total_epochs)))
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr


def huber_loss(e, d):
    """Huber loss."""
    a = (abs(e) <= d).float()
    b = (abs(e) > d).float()
    return a * e ** 2 / 2 + b * d * (abs(e) - d / 2)


def mse_loss(e):
    """MSE loss."""
    return e ** 2 / 2


def get_gard_norm(parameters):
    """Get gradient norm."""
    norm = 0.0
    for param in parameters:
        if param.grad is not None:
            norm += torch.sum(param.grad ** 2).item()
    return np.sqrt(norm)
