"""
Actor-Critic networks for Hierarchical Communication.

Key features:
- Actor: Uses local observations only (decentralized execution)
- Critic: Uses hierarchical communication with strong and weak connections
"""

import torch
import torch.nn as nn
from hierarchical_comm.algorithms.utils.util import init, check, get_shape_from_obs_space, MLPBase, RNNLayer
from hierarchical_comm.algorithms.utils.act import ACTLayer
from hierarchical_comm.algorithms.utils.communication_module import HierarchicalCommunication


class Actor(nn.Module):
    """
    Actor network for policy.
    Only uses local observations for decentralized execution.
    """
    
    def __init__(self, args, obs_space, action_space, device=torch.device("cpu")):
        super().__init__()
        self.hidden_size = args.hidden_size
        self._gain = args.gain
        self._use_orthogonal = args.use_orthogonal
        self._recurrent_N = args.recurrent_N
        self.tpdv = dict(dtype=torch.float32, device=device)
        
        obs_shape = get_shape_from_obs_space(obs_space)
        
        # Base feature extractor
        self.base = MLPBase(args, obs_shape, hidden_size=self.hidden_size)
        
        # RNN for temporal dependencies
        self.rnn = RNNLayer(
            self.hidden_size,
            self.hidden_size,
            self._recurrent_N,
            self._use_orthogonal
        )
        
        # Action output layer
        self.act = ACTLayer(action_space, self.hidden_size, self._use_orthogonal, self._gain)
        
        self.to(device)
    
    def forward(self, obs, rnn_states, masks, available_actions=None, deterministic=False):
        """
        Compute actions and log probs.
        
        Args:
            obs: Local observations [batch, obs_dim]
            rnn_states: RNN hidden states [num_layers, batch, hidden_dim]
            masks: RNN masks [batch, 1]
            available_actions: Available actions mask
            deterministic: Whether to use mode or sample
        
        Returns:
            actions, action_log_probs, rnn_states
        """
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)
        
        # Extract features
        actor_features = self.base(obs)
        
        # RNN processing
        actor_features, rnn_states = self.rnn(actor_features.unsqueeze(0), rnn_states, masks.unsqueeze(0))
        actor_features = actor_features.squeeze(0)
        
        # Get actions
        actions, action_log_probs = self.act(actor_features, available_actions, deterministic)
        
        return actions, action_log_probs, rnn_states
    
    def evaluate_actions(self, obs, rnn_states, action, masks, available_actions=None, active_masks=None):
        """
        Evaluate actions for training.
        
        Args:
            obs: Observations
            rnn_states: RNN states
            action: Actions to evaluate
            masks: RNN masks
            available_actions: Available actions mask
            active_masks: Active agent masks
        
        Returns:
            action_log_probs, dist_entropy
        """
        obs = check(obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        action = check(action).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        
        if available_actions is not None:
            available_actions = check(available_actions).to(**self.tpdv)
        if active_masks is not None:
            active_masks = check(active_masks).to(**self.tpdv)
        
        # Extract features
        actor_features = self.base(obs)
        
        # RNN processing
        actor_features, rnn_states = self.rnn(actor_features.unsqueeze(0), rnn_states, masks.unsqueeze(0))
        actor_features = actor_features.squeeze(0)
        
        # Evaluate actions
        action_log_probs, dist_entropy = self.act.evaluate_actions(
            actor_features, action, available_actions,
            active_masks if getattr(self, '_use_policy_active_masks', True) else None
        )
        
        return action_log_probs, dist_entropy


class HierarchicalCritic(nn.Module):
    """
    Critic network with hierarchical communication.
    
    Features:
    - Strong connections: Intra-group detailed information sharing
    - Weak connections: Inter-group compressed key information sharing
    """
    
    def __init__(self, args, cent_obs_space, n_agents, device=torch.device("cpu")):
        super().__init__()
        self.hidden_size = args.hidden_size
        self._use_orthogonal = args.use_orthogonal
        self._recurrent_N = args.recurrent_N
        self._use_popart = getattr(args, 'use_popart', False)
        self.tpdv = dict(dtype=torch.float32, device=device)
        
        self.n_agents = n_agents
        self.ally_features = getattr(args, 'ally_features', 8)
        
        # Communication parameters
        self.strong_sparsity = getattr(args, 'strong_sparsity', 0.3)
        self.weak_sparsity = getattr(args, 'weak_sparsity', 0.1)
        self.strong_dim = getattr(args, 'strong_dim', 64)
        self.weak_dim = getattr(args, 'weak_dim', 32)
        self.comm_heads = getattr(args, 'comm_heads', 4)
        self.gumbel_tau = getattr(args, 'gumbel_tau', 0.1)
        
        # Process centralized observation
        cent_obs_shape = get_shape_from_obs_space(cent_obs_space)
        
        # Base feature extractor - processes concatenated agent observations
        self.base = MLPBase(args, cent_obs_shape, hidden_size=self.hidden_size)
        
        # RNN for temporal dependencies
        self.rnn = RNNLayer(
            self.hidden_size,
            self.hidden_size,
            self._recurrent_N,
            self._use_orthogonal
        )
        
        # Hierarchical communication module
        self.comm_module = HierarchicalCommunication(
            input_dim=self.hidden_size,
            n_agents=n_agents,
            strong_dim=self.strong_dim,
            weak_dim=self.weak_dim,
            output_dim=self.hidden_size,
            n_heads=self.comm_heads,
            strong_sparsity=self.strong_sparsity,
            weak_sparsity=self.weak_sparsity,
            gumbel_tau=self.gumbel_tau,
            dropout=0.0
        )
        
        # Value output with PopArt normalization (optional)
        init_method = [nn.init.xavier_uniform_, nn.init.orthogonal_][self._use_orthogonal]
        
        def init_(m):
            return init(m, init_method, lambda x: nn.init.constant_(x, 0))
        
        if self._use_popart:
            from hierarchical_comm.algorithms.utils.util import PopArt
            self.v_out = init_(PopArt(self.hidden_size, 1, device=device))
        else:
            self.v_out = init_(nn.Linear(self.hidden_size, 1))
        
        self.to(device)
    
    def forward(self, cent_obs, rnn_states, masks, training=True):
        """
        Compute value predictions with hierarchical communication.
        
        Args:
            cent_obs: Centralized observations [batch, n_agents, obs_dim]
            rnn_states: RNN hidden states [num_layers, batch * n_agents, hidden_dim]
            masks: RNN masks [batch * n_agents, 1]
            training: Whether in training mode
        
        Returns:
            values: Value predictions [batch, n_agents, 1]
            rnn_states: Updated RNN states
            comm_info: Communication information dict
        """
        cent_obs = check(cent_obs).to(**self.tpdv)
        rnn_states = check(rnn_states).to(**self.tpdv)
        masks = check(masks).to(**self.tpdv)
        
        batch_size = cent_obs.shape[0] // self.n_agents if len(cent_obs.shape) == 2 else cent_obs.shape[0]
        
        # Reshape if needed
        if len(cent_obs.shape) == 2:
            cent_obs = cent_obs.view(batch_size, self.n_agents, -1)
        
        # Extract features for each agent
        critic_features = self.base(cent_obs.view(-1, cent_obs.shape[-1]))
        critic_features = critic_features.view(batch_size, self.n_agents, -1)
        
        # RNN processing (reshape for RNN)
        critic_features_flat = critic_features.view(-1, critic_features.shape[-1])
        critic_features_rnn, rnn_states = self.rnn(
            critic_features_flat.unsqueeze(0),
            rnn_states,
            masks.unsqueeze(0)
        )
        critic_features = critic_features_rnn.squeeze(0).view(batch_size, self.n_agents, -1)
        
        # Hierarchical communication
        comm_out, strong_adj, weak_adj, comm_info = self.comm_module(critic_features, training)
        
        # Compute values
        values = self.v_out(comm_out.view(-1, comm_out.shape[-1]))
        values = values.view(batch_size, self.n_agents, 1)
        
        # Add connection info to comm_info
        comm_info['strong_adj'] = strong_adj
        comm_info['weak_adj'] = weak_adj
        
        return values, rnn_states, comm_info
