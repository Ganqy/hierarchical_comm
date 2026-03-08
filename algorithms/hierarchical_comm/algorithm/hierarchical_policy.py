"""
Policy wrapper for Hierarchical Communication.
Combines actor and hierarchical critic.
"""

import torch
from hierarchical_comm.algorithms.hierarchical_comm.algorithm.actor_critic import Actor, HierarchicalCritic


class HierarchicalPolicy:
    """
    Policy class wrapping actor and hierarchical critic.
    
    Actor uses local observations (decentralized execution).
    Critic uses hierarchical communication (centralized training).
    """
    
    def __init__(self, args, obs_space, cent_obs_space, act_space, n_agents, device=torch.device("cpu")):
        self.device = device
        self.args = args
        self.n_agents = n_agents
        
        # Actor (decentralized)
        self.actor = Actor(args, obs_space, act_space, device)
        
        # Critic (centralized with hierarchical communication)
        self.critic = HierarchicalCritic(args, cent_obs_space, n_agents, device)
        
        # Optimizers
        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=args.lr,
            eps=getattr(args, 'opti_eps', 1e-5),
            weight_decay=getattr(args, 'weight_decay', 0)
        )
        
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=args.critic_lr,
            eps=getattr(args, 'opti_eps', 1e-5),
            weight_decay=getattr(args, 'weight_decay', 0)
        )
        
        # Learning rate schedulers
        self.lr = args.lr
        self.critic_lr = args.critic_lr
    
    def get_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic, masks,
                    available_actions=None, deterministic=False):
        """
        Get actions and value predictions.
        
        Args:
            cent_obs: Centralized observations for critic
            obs: Local observations for actor
            rnn_states_actor: Actor RNN states
            rnn_states_critic: Critic RNN states
            masks: RNN masks
            available_actions: Available actions mask
            deterministic: Whether to use mode or sample
        
        Returns:
            values, actions, action_log_probs, rnn_states_actor, rnn_states_critic
        """
        # Get actions from actor (decentralized)
        actions, action_log_probs, rnn_states_actor = self.actor(
            obs, rnn_states_actor, masks, available_actions, deterministic
        )
        
        # Get values from critic (centralized with communication)
        values, rnn_states_critic, comm_info = self.critic(
            cent_obs, rnn_states_critic, masks, training=True
        )
        
        return values, actions, action_log_probs, rnn_states_actor, rnn_states_critic, comm_info
    
    def get_values(self, cent_obs, rnn_states_critic, masks):
        """Get value predictions only."""
        values, _, _ = self.critic(cent_obs, rnn_states_critic, masks, training=False)
        return values
    
    def evaluate_actions(self, cent_obs, obs, rnn_states_actor, rnn_states_critic,
                        actions, masks, available_actions=None, active_masks=None):
        """
        Evaluate actions for training.
        
        Returns:
            values, action_log_probs, dist_entropy, comm_info
        """
        # Evaluate actions with actor
        action_log_probs, dist_entropy = self.actor.evaluate_actions(
            obs, rnn_states_actor, actions, masks, available_actions, active_masks
        )
        
        # Get values with critic
        values, _, comm_info = self.critic(cent_obs, rnn_states_critic, masks, training=True)
        
        return values, action_log_probs, dist_entropy, comm_info
    
    def act(self, obs, rnn_states_actor, masks, available_actions=None, deterministic=False):
        """Act (decentralized execution)."""
        actions, _, rnn_states_actor = self.actor(obs, rnn_states_actor, masks, available_actions, deterministic)
        return actions, rnn_states_actor
    
    def lr_decay(self, episode, episodes):
        """Decay learning rates."""
        from hierarchical_comm.algorithms.utils.util import update_linear_schedule
        update_linear_schedule(self.actor_optimizer, episode, episodes, self.lr)
        update_linear_schedule(self.critic_optimizer, episode, episodes, self.critic_lr)
    
    def save(self, save_dir, episode):
        """Save model."""
        torch.save({
            'actor': self.actor.state_dict(),
            'critic': self.critic.state_dict(),
            'actor_optimizer': self.actor_optimizer.state_dict(),
            'critic_optimizer': self.critic_optimizer.state_dict()
        }, f"{save_dir}/model_{episode}.pt")
    
    def load(self, load_dir):
        """Load model."""
        checkpoint = torch.load(load_dir, map_location=self.device)
        self.actor.load_state_dict(checkpoint['actor'])
        self.critic.load_state_dict(checkpoint['critic'])
        self.actor_optimizer.load_state_dict(checkpoint['actor_optimizer'])
        self.critic_optimizer.load_state_dict(checkpoint['critic_optimizer'])
    
    def prep_training(self):
        """Set to training mode."""
        self.actor.train()
        self.critic.train()
    
    def prep_rollout(self):
        """Set to evaluation mode."""
        self.actor.eval()
        self.critic.eval()
