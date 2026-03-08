"""
Hierarchical MAPPO (Multi-Agent PPO) with Hierarchical Communication.

Extends MAPPO with:
- Strong connections for intra-group detailed communication
- Weak connections for inter-group compressed communication
"""

import numpy as np
import torch
import torch.nn as nn
from hierarchical_comm.algorithms.utils.util import get_gard_norm, huber_loss, mse_loss


class HierarchicalMAPPO:
    """
    Trainer for Hierarchical MAPPO algorithm.
    
    Features:
    - PPO policy gradient with importance sampling
    - Value function clipping
    - Hierarchical communication in critic
    - Communication regularization
    """
    
    def __init__(self, args, policy, device=torch.device("cpu")):
        self.device = device
        self.tpdv = dict(dtype=torch.float32, device=device)
        self.policy = policy
        
        # PPO hyperparameters
        self.clip_param = args.clip_param
        self.ppo_epoch = args.ppo_epoch
        self.num_mini_batch = args.num_mini_batch
        self.value_loss_coef = args.value_loss_coef
        self.entropy_coef = args.entropy_coef
        self.max_grad_norm = args.max_grad_norm
        
        # Options
        self._use_max_grad_norm = args.use_max_grad_norm
        self._use_clipped_value_loss = args.use_clipped_value_loss
        self._use_huber_loss = args.use_huber_loss
        self._use_popart = args.use_popart
        self._use_valuenorm = args.use_valuenorm
        self._use_value_active_masks = args.use_value_active_masks
        self._use_policy_active_masks = args.use_policy_active_masks
        
        # Communication regularization
        self.comm_reg_coef = getattr(args, 'comm_reg_coef', 0.01)
        self.target_strong_sparsity = getattr(args, 'strong_sparsity', 0.3)
        self.target_weak_sparsity = getattr(args, 'weak_sparsity', 0.1)
        
        # Value normalization
        if self._use_popart or self._use_valuenorm:
            self.value_normalizer = self.policy.critic.v_out if self._use_popart else None
    
    def cal_value_loss(self, values, value_preds_batch, return_batch, active_masks_batch):
        """
        Calculate value function loss.
        
        Args:
            values: Current value predictions
            value_preds_batch: Old value predictions
            return_batch: Return targets
            active_masks_batch: Active agent masks
        """
        # Value clipping
        value_pred_clipped = value_preds_batch + \
            (values - value_preds_batch).clamp(-self.clip_param, self.clip_param)
        
        # Normalize returns if needed
        if self._use_popart or self._use_valuenorm:
            if hasattr(self, 'value_normalizer') and self.value_normalizer is not None:
                self.value_normalizer.update(return_batch)
                error_clipped = self.value_normalizer.normalize(return_batch) - value_pred_clipped
                error_original = self.value_normalizer.normalize(return_batch) - values
            else:
                error_clipped = return_batch - value_pred_clipped
                error_original = return_batch - values
        else:
            error_clipped = return_batch - value_pred_clipped
            error_original = return_batch - values
        
        # Loss function
        if self._use_huber_loss:
            value_loss_clipped = huber_loss(error_clipped, getattr(self, 'huber_delta', 10.0))
            value_loss_original = huber_loss(error_original, getattr(self, 'huber_delta', 10.0))
        else:
            value_loss_clipped = mse_loss(error_clipped)
            value_loss_original = mse_loss(error_original)
        
        # Clipped value loss
        if self._use_clipped_value_loss:
            value_loss = torch.max(value_loss_original, value_loss_clipped)
        else:
            value_loss = value_loss_original
        
        # Mask and average
        if self._use_value_active_masks:
            value_loss = (value_loss * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            value_loss = value_loss.mean()
        
        return value_loss
    
    def cal_comm_regularization(self, comm_info):
        """
        Calculate communication regularization loss.
        
        Encourages sparsity in connections to match target sparsity.
        """
        strong_probs = comm_info['strong_probs']
        weak_probs = comm_info['weak_probs']
        
        # Sparsity regularization (encourage binary connections)
        strong_sparsity_loss = -(strong_probs * torch.log(strong_probs + 1e-10) + 
                                 (1 - strong_probs) * torch.log(1 - strong_probs + 1e-10))
        weak_sparsity_loss = -(weak_probs * torch.log(weak_probs + 1e-10) + 
                               (1 - weak_probs) * torch.log(1 - weak_probs + 1e-10))
        
        # Entropy bonus (encourage exploration in connection learning)
        strong_entropy = -torch.mean(strong_probs * torch.log(strong_probs + 1e-10))
        weak_entropy = -torch.mean(weak_probs * torch.log(weak_probs + 1e-10))
        
        # Combined loss
        sparsity_reg = strong_sparsity_loss.mean() + weak_sparsity_loss.mean()
        entropy_bonus = strong_entropy + weak_entropy
        
        return self.comm_reg_coef * sparsity_reg - 0.001 * entropy_bonus
    
    def ppo_update(self, sample, update_actor=True):
        """
        Single PPO update step.
        
        Args:
            sample: Data batch from buffer
            update_actor: Whether to update actor
        
        Returns:
            Dictionary with training statistics
        """
        (share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch,
         actions_batch, value_preds_batch, return_batch, masks_batch, active_masks_batch,
         old_action_log_probs_batch, adv_targ, available_actions_batch) = sample
        
        # Convert to tensors
        old_action_log_probs_batch = old_action_log_probs_batch.to(**self.tpdv)
        adv_targ = adv_targ.to(**self.tpdv)
        value_preds_batch = value_preds_batch.to(**self.tpdv)
        return_batch = return_batch.to(**self.tpdv)
        active_masks_batch = active_masks_batch.to(**self.tpdv)
        
        # Evaluate actions and get values
        values, action_log_probs, dist_entropy, comm_info = self.policy.evaluate_actions(
            share_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch,
            actions_batch, masks_batch, available_actions_batch, active_masks_batch
        )
        
        # Actor loss (policy gradient)
        imp_weights = torch.exp(action_log_probs - old_action_log_probs_batch)
        surr1 = imp_weights * adv_targ
        surr2 = torch.clamp(imp_weights, 1.0 - self.clip_param, 1.0 + self.clip_param) * adv_targ
        
        if self._use_policy_active_masks:
            policy_action_loss = (-torch.sum(
                torch.min(surr1, surr2), dim=-1, keepdim=True
            ) * active_masks_batch).sum() / active_masks_batch.sum()
        else:
            policy_action_loss = -torch.sum(
                torch.min(surr1, surr2), dim=-1, keepdim=True
            ).mean()
        
        # Critic loss (value function)
        value_loss = self.cal_value_loss(values, value_preds_batch, return_batch, active_masks_batch)
        
        # Communication regularization
        comm_loss = self.cal_comm_regularization(comm_info)
        
        # Update actor
        if update_actor:
            self.policy.actor_optimizer.zero_grad()
            actor_loss = policy_action_loss - dist_entropy * self.entropy_coef
            actor_loss.backward()
            
            if self._use_max_grad_norm:
                actor_grad_norm = nn.utils.clip_grad_norm_(
                    self.policy.actor.parameters(), self.max_grad_norm
                )
            else:
                actor_grad_norm = get_gard_norm(self.policy.actor.parameters())
            
            self.policy.actor_optimizer.step()
        else:
            actor_grad_norm = 0
            policy_action_loss = torch.tensor(0.0)
            dist_entropy = torch.tensor(0.0)
        
        # Update critic
        self.policy.critic_optimizer.zero_grad()
        critic_loss = self.value_loss_coef * value_loss + comm_loss
        critic_loss.backward()
        
        if self._use_max_grad_norm:
            critic_grad_norm = nn.utils.clip_grad_norm_(
                self.policy.critic.parameters(), self.max_grad_norm
            )
        else:
            critic_grad_norm = get_gard_norm(self.policy.critic.parameters())
        
        self.policy.critic_optimizer.step()
        
        return {
            'value_loss': value_loss.item(),
            'policy_loss': policy_action_loss.item(),
            'dist_entropy': dist_entropy.item() if torch.is_tensor(dist_entropy) else dist_entropy,
            'actor_grad_norm': actor_grad_norm if torch.is_tensor(actor_grad_norm) else actor_grad_norm,
            'critic_grad_norm': critic_grad_norm.item() if torch.is_tensor(critic_grad_norm) else critic_grad_norm,
            'comm_loss': comm_loss.item(),
            'ratio': imp_weights.mean().item(),
            'strong_density': comm_info['strong_density'].item(),
            'weak_density': comm_info['weak_density'].item()
        }
    
    def train(self, buffer, update_actor=True):
        """
        Perform training update.
        
        Args:
            buffer: Replay buffer with collected data
            update_actor: Whether to update actor
        
        Returns:
            Dictionary with average training statistics
        """
        # Compute advantages
        if self._use_popart or self._use_valuenorm:
            advantages = buffer.returns[:-1] - self.value_normalizer.denormalize(buffer.value_preds[:-1])
        else:
            advantages = buffer.returns[:-1] - buffer.value_preds[:-1]
        
        # Normalize advantages
        advantages_copy = advantages.copy()
        advantages_copy[buffer.active_masks[:-1] == 0.0] = np.nan
        mean_advantages = np.nanmean(advantages_copy)
        std_advantages = np.nanstd(advantages_copy)
        advantages = (advantages - mean_advantages) / (std_advantages + 1e-5)
        
        # Training statistics
        train_info = {}
        train_info['value_loss'] = 0
        train_info['policy_loss'] = 0
        train_info['dist_entropy'] = 0
        train_info['actor_grad_norm'] = 0
        train_info['critic_grad_norm'] = 0
        train_info['comm_loss'] = 0
        train_info['ratio'] = 0
        train_info['strong_density'] = 0
        train_info['weak_density'] = 0
        
        # PPO epochs
        for _ in range(self.ppo_epoch):
            # Generate mini-batches
            data_generator = buffer.recurrent_generator(
                advantages, self.num_mini_batch, self.policy.args.data_chunk_length
            )
            
            for sample in data_generator:
                # Update
                update_info = self.ppo_update(sample, update_actor)
                
                # Accumulate statistics
                for k, v in update_info.items():
                    if k in train_info:
                        train_info[k] += v
        
        # Average statistics
        num_updates = self.ppo_epoch * self.num_mini_batch
        for k in train_info.keys():
            train_info[k] /= num_updates
        
        return train_info
    
    def prep_training(self):
        """Prepare for training."""
        self.policy.prep_training()
    
    def prep_rollout(self):
        """Prepare for rollout."""
        self.policy.prep_rollout()
