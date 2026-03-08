"""Action layer for outputting actions."""

import torch
import torch.nn as nn
from .distributions import Categorical, DiagGaussian, Bernoulli


class ACTLayer(nn.Module):
    """Action output layer supporting various action space types."""
    
    def __init__(self, action_space, inputs_dim, use_orthogonal, gain):
        super().__init__()
        self.multi_discrete = False
        self.mixed_action = False
        self.mujoco_box = False
        
        if action_space.__class__.__name__ == "Discrete":
            action_dim = action_space.n
            self.action_out = Categorical(inputs_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == "Box":
            self.mujoco_box = True
            action_dim = action_space.shape[0]
            self.action_out = DiagGaussian(inputs_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == "MultiBinary":
            action_dim = action_space.shape[0]
            self.action_out = Bernoulli(inputs_dim, action_dim, use_orthogonal, gain)
        elif action_space.__class__.__name__ == "MultiDiscrete":
            self.multi_discrete = True
            action_dims = action_space.high - action_space.low + 1
            self.action_outs = nn.ModuleList([
                Categorical(inputs_dim, action_dim, use_orthogonal, gain)
                for action_dim in action_dims
            ])
        else:
            raise NotImplementedError(f"Action space {action_space.__class__.__name__} not supported")
    
    def forward(self, x, available_actions=None, deterministic=False):
        """
        Compute actions and log probs.
        
        Args:
            x: Input features
            available_actions: Mask for available actions
            deterministic: Whether to sample or use mode
        
        Returns:
            actions: Sampled actions
            action_log_probs: Log probabilities
        """
        if self.multi_discrete:
            actions = []
            action_log_probs = []
            for action_out in self.action_outs:
                action_logit = action_out(x)
                action = action_logit.mode() if deterministic else action_logit.sample()
                action_log_prob = action_logit.log_probs(action)
                actions.append(action)
                action_log_probs.append(action_log_prob)
            
            actions = torch.cat(actions, -1)
            action_log_probs = torch.cat(action_log_probs, -1).sum(-1, keepdim=True)
        
        elif self.mujoco_box:
            action_logits = self.action_out(x)
            actions = action_logits.mode() if deterministic else action_logits.sample()
            action_log_probs = action_logits.log_probs(actions)
        
        else:
            action_logits = self.action_out(x, available_actions)
            actions = action_logits.mode() if deterministic else action_logits.sample()
            action_log_probs = action_logits.log_probs(actions)
        
        return actions, action_log_probs
    
    def evaluate_actions(self, x, action, available_actions=None, active_masks=None):
        """
        Evaluate log probs and entropy for given actions.
        
        Args:
            x: Input features
            action: Actions to evaluate
            available_actions: Available actions mask
            active_masks: Active agent masks
        
        Returns:
            action_log_probs: Log probabilities
            dist_entropy: Distribution entropy
        """
        if self.multi_discrete:
            action = torch.transpose(action, 0, 1)
            action_log_probs = []
            dist_entropy = []
            
            for action_out, act in zip(self.action_outs, action):
                action_logit = action_out(x)
                action_log_probs.append(action_logit.log_probs(act))
                
                if active_masks is not None:
                    dist_entropy.append(
                        (action_logit.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
                    )
                else:
                    dist_entropy.append(action_logit.entropy().mean())
            
            action_log_probs = torch.cat(action_log_probs, -1)
            dist_entropy = sum(dist_entropy) / len(dist_entropy)
        
        elif self.mujoco_box:
            action_logits = self.action_out(x)
            action_log_probs = action_logits.log_probs(action)
            
            if active_masks is not None:
                dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
            else:
                dist_entropy = action_logits.entropy().mean()
        
        else:
            action_logits = self.action_out(x, available_actions)
            action_log_probs = action_logits.log_probs(action)
            
            if active_masks is not None:
                dist_entropy = (action_logits.entropy() * active_masks.squeeze(-1)).sum() / active_masks.sum()
            else:
                dist_entropy = action_logits.entropy().mean()
        
        return action_log_probs, dist_entropy
    
    def get_probs(self, x, available_actions=None):
        """Get action probabilities."""
        if self.multi_discrete:
            action_probs = []
            for action_out in self.action_outs:
                action_logit = action_out(x)
                action_probs.append(action_logit.probs)
            action_probs = torch.cat(action_probs, -1)
        else:
            action_logits = self.action_out(x, available_actions)
            action_probs = action_logits.probs
        
        return action_probs
