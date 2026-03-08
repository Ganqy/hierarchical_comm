"""Distribution classes for action sampling."""

import torch
import torch.nn as nn
import numpy as np
from .util import init


class Categorical(nn.Module):
    """Categorical distribution for discrete actions."""
    
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super().__init__()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)
        
        self.linear = init_(nn.Linear(num_inputs, num_outputs))
    
    def forward(self, x, available_actions=None):
        x = self.linear(x)
        
        if available_actions is not None:
            x = torch.where(available_actions == 1, x, torch.tensor(-1e10, device=x.device, dtype=x.dtype))
        
        return FixedCategorical(logits=x)


class FixedCategorical(torch.distributions.Categorical):
    """Fixed categorical distribution with log_probs method."""
    
    def log_probs(self, actions):
        return super().log_prob(actions).unsqueeze(-1)
    
    def entropy(self):
        p = self.probs
        return -(p * p.log()).sum(-1, keepdim=True)


class DiagGaussian(nn.Module):
    """Diagonal Gaussian distribution for continuous actions."""
    
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super().__init__()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)
        
        self.mean = init_(nn.Linear(num_inputs, num_outputs))
        self.logstd = nn.Parameter(torch.zeros(num_outputs))
    
    def forward(self, x):
        action_mean = self.mean(x)
        return FixedNormal(action_mean, self.logstd.exp())


class FixedNormal(torch.distributions.Normal):
    """Fixed normal distribution with log_probs method."""
    
    def log_probs(self, actions):
        return super().log_prob(actions).sum(-1, keepdim=True)
    
    def entropy(self):
        return super().entropy().sum(-1)


class Bernoulli(nn.Module):
    """Bernoulli distribution for binary actions."""
    
    def __init__(self, num_inputs, num_outputs, use_orthogonal=True, gain=0.01):
        super().__init__()
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][use_orthogonal]
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0), gain)
        
        self.linear = init_(nn.Linear(num_inputs, num_outputs))
    
    def forward(self, x):
        x = self.linear(x)
        return FixedBernoulli(logits=x)


class FixedBernoulli(torch.distributions.Bernoulli):
    """Fixed Bernoulli distribution with log_probs method."""
    
    def log_probs(self, actions):
        return super().log_prob(actions).sum(-1, keepdim=True)
    
    def entropy(self):
        return super().entropy().sum(-1, keepdim=True)
