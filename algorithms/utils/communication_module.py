"""
Hierarchical Communication Module
Implements strong and weak connection modes for multi-agent communication.

Strong Connection: Intra-group detailed information sharing (similar to GTDE)
Weak Connection: Inter-group compressed key information sharing
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple
import numpy as np


class GumbelSigmoid(nn.Module):
    """Gumbel-Sigmoid sampling for differentiable discrete sampling."""
    
    def __init__(self, tau: float = 0.1, hard: bool = True):
        super().__init__()
        self.tau = tau
        self.hard = hard
    
    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Args:
            logits: Input logits before sigmoid
        Returns:
            Sampled binary values with straight-through estimator
        """
        # Gumbel noise
        gumbels1 = -torch.empty_like(logits).exponential_().log()
        gumbels2 = -torch.empty_like(logits).exponential_().log()
        
        # Gumbel-Sigmoid trick
        y_soft = torch.sigmoid((logits + gumbels1 - gumbels2) / self.tau)
        
        if self.hard:
            # Straight-through estimator
            y_hard = (y_soft > 0.5).float()
            return (y_hard - y_soft).detach() + y_soft
        else:
            return y_soft


class ConnectionLearner(nn.Module):
    """
    Learns strong and weak connection matrices for hierarchical communication.
    
    Strong connections: Detailed intra-group communication
    Weak connections: Compressed inter-group communication
    """
    
    def __init__(
        self,
        input_dim: int,
        n_agents: int,
        strong_sparsity: float = 0.3,
        weak_sparsity: float = 0.1,
        hidden_dim: int = 64,
        use_gumbel: bool = True,
        gumbel_tau: float = 0.1
    ):
        super().__init__()
        self.n_agents = n_agents
        self.strong_sparsity = strong_sparsity
        self.weak_sparsity = weak_sparsity
        self.use_gumbel = use_gumbel
        
        # Feature encoder for connection prediction
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.LayerNorm(hidden_dim)
        )
        
        # Strong connection predictor (intra-group)
        self.strong_link_predictor = nn.Linear(hidden_dim, n_agents)
        
        # Weak connection predictor (inter-group)
        self.weak_link_predictor = nn.Linear(hidden_dim, n_agents)
        
        # Gumbel sampler
        self.gumbel_sigmoid = GumbelSigmoid(tau=gumbel_tau, hard=True)
        
        # Ensure self-connections
        self.register_buffer('self_mask', torch.eye(n_agents))
        
    def forward(self, features: torch.Tensor, training: bool = True) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            features: Agent features [batch_size, n_agents, input_dim]
            training: Whether in training mode
        
        Returns:
            strong_adj: Strong connection adjacency matrix [batch_size, n_agents, n_agents]
            weak_adj: Weak connection adjacency matrix [batch_size, n_agents, n_agents]
        """
        batch_size, n_agents, _ = features.shape
        
        # Encode features
        encoded = self.encoder(features)  # [batch, n_agents, hidden_dim]
        
        # Predict connection logits
        strong_logits = self.strong_link_predictor(encoded)  # [batch, n_agents, n_agents]
        weak_logits = self.weak_link_predictor(encoded)  # [batch, n_agents, n_agents]
        
        if training and self.use_gumbel:
            # Gumbel-Sigmoid sampling during training
            strong_probs = torch.sigmoid(strong_logits)
            weak_probs = torch.sigmoid(weak_logits)
            
            strong_adj = self.gumbel_sigmoid(strong_logits)
            weak_adj = self.gumbel_sigmoid(weak_logits)
        else:
            # Deterministic during execution
            strong_probs = torch.sigmoid(strong_logits)
            weak_probs = torch.sigmoid(weak_logits)
            
            # k-hot selection based on sparsity
            strong_adj = self._k_hot_select(strong_probs, self.strong_sparsity)
            weak_adj = self._k_hot_select(weak_probs, self.weak_sparsity)
        
        # Ensure self-connections (diagonal = 1)
        strong_adj = strong_adj + self.self_mask.unsqueeze(0) - strong_adj * self.self_mask.unsqueeze(0)
        weak_adj = weak_adj + self.self_mask.unsqueeze(0) - weak_adj * self.self_mask.unsqueeze(0)
        
        # Remove weak connections where strong connections exist (avoid redundancy)
        weak_adj = weak_adj * (1 - strong_adj)
        
        return strong_adj, weak_adj, strong_probs, weak_probs
    
    def _k_hot_select(self, probs: torch.Tensor, sparsity: float) -> torch.Tensor:
        """Select top-k connections based on sparsity."""
        batch_size, n_agents, _ = probs.shape
        k = max(1, int(sparsity * n_agents))
        
        # Get top-k indices
        _, top_k_indices = torch.topk(probs, k, dim=-1)
        
        # Create binary mask
        adj = torch.zeros_like(probs)
        adj.scatter_(-1, top_k_indices, 1.0)
        
        return adj


class HierarchicalGAT(nn.Module):
    """
    Graph Attention Network for hierarchical communication.
    Handles both strong and weak connections with different aggregation strategies.
    """
    
    def __init__(
        self,
        input_dim: int,
        strong_dim: int,
        weak_dim: int,
        output_dim: int,
        n_heads: int = 4,
        dropout: float = 0.0
    ):
        super().__init__()
        self.input_dim = input_dim
        self.strong_dim = strong_dim
        self.weak_dim = weak_dim
        self.output_dim = output_dim
        self.n_heads = n_heads
        
        # Strong connection processing (detailed information)
        self.strong_query = nn.Linear(input_dim, strong_dim * n_heads)
        self.strong_key = nn.Linear(input_dim, strong_dim * n_heads)
        self.strong_value = nn.Linear(input_dim, strong_dim * n_heads)
        
        # Weak connection processing (compressed information)
        self.weak_compress = nn.Sequential(
            nn.Linear(input_dim, weak_dim),
            nn.ReLU(),
            nn.LayerNorm(weak_dim)
        )
        self.weak_query = nn.Linear(weak_dim, weak_dim * n_heads)
        self.weak_key = nn.Linear(weak_dim, weak_dim * n_heads)
        self.weak_value = nn.Linear(weak_dim, weak_dim * n_heads)
        
        # Output projection
        self.output_proj = nn.Sequential(
            nn.Linear(strong_dim * n_heads + weak_dim * n_heads, output_dim),
            nn.ReLU(),
            nn.LayerNorm(output_dim)
        )
        
        self.dropout = nn.Dropout(dropout)
        self.scale_strong = np.sqrt(strong_dim)
        self.scale_weak = np.sqrt(weak_dim)
        
    def forward(
        self,
        x: torch.Tensor,
        strong_adj: torch.Tensor,
        weak_adj: torch.Tensor
    ) -> torch.Tensor:
        """
        Args:
            x: Node features [batch, n_agents, input_dim]
            strong_adj: Strong connection adjacency [batch, n_agents, n_agents]
            weak_adj: Weak connection adjacency [batch, n_agents, n_agents]
        
        Returns:
            output: Aggregated features [batch, n_agents, output_dim]
        """
        batch_size, n_agents, _ = x.shape
        
        # Strong connection attention
        Q_strong = self.strong_query(x).view(batch_size, n_agents, self.n_heads, self.strong_dim)
        K_strong = self.strong_key(x).view(batch_size, n_agents, self.n_heads, self.strong_dim)
        V_strong = self.strong_value(x).view(batch_size, n_agents, self.n_heads, self.strong_dim)
        
        # Compute attention scores [batch, n_agents, n_agents, n_heads]
        strong_scores = torch.einsum('bihd,bjhd->bijh', Q_strong, K_strong) / self.scale_strong
        
        # Apply strong connection mask
        strong_mask = strong_adj.unsqueeze(-1).expand(-1, -1, -1, self.n_heads)
        strong_scores = strong_scores.masked_fill(strong_mask == 0, float('-inf'))
        strong_attn = F.softmax(strong_scores, dim=2)
        strong_attn = torch.nan_to_num(strong_attn, 0.0)  # Handle -inf rows
        strong_attn = self.dropout(strong_attn)
        
        # Aggregate strong information
        strong_out = torch.einsum('bijh,bjhd->bihd', strong_attn, V_strong)
        strong_out = strong_out.reshape(batch_size, n_agents, -1)
        
        # Weak connection attention (compressed features)
        x_weak = self.weak_compress(x)
        Q_weak = self.weak_query(x_weak).view(batch_size, n_agents, self.n_heads, self.weak_dim)
        K_weak = self.weak_key(x_weak).view(batch_size, n_agents, self.n_heads, self.weak_dim)
        V_weak = self.weak_value(x_weak).view(batch_size, n_agents, self.n_heads, self.weak_dim)
        
        weak_scores = torch.einsum('bihd,bjhd->bijh', Q_weak, K_weak) / self.scale_weak
        
        # Apply weak connection mask
        weak_mask = weak_adj.unsqueeze(-1).expand(-1, -1, -1, self.n_heads)
        weak_scores = weak_scores.masked_fill(weak_mask == 0, float('-inf'))
        weak_attn = F.softmax(weak_scores, dim=2)
        weak_attn = torch.nan_to_num(weak_attn, 0.0)
        weak_attn = self.dropout(weak_attn)
        
        # Aggregate weak information
        weak_out = torch.einsum('bijh,bjhd->bihd', weak_attn, V_weak)
        weak_out = weak_out.reshape(batch_size, n_agents, -1)
        
        # Concatenate strong and weak information
        combined = torch.cat([strong_out, weak_out], dim=-1)
        output = self.output_proj(combined)
        
        return output


class HierarchicalCommunication(nn.Module):
    """
    Complete hierarchical communication module combining connection learning and message passing.
    """
    
    def __init__(
        self,
        input_dim: int,
        n_agents: int,
        strong_dim: int = 64,
        weak_dim: int = 32,
        output_dim: int = 64,
        n_heads: int = 4,
        strong_sparsity: float = 0.3,
        weak_sparsity: float = 0.1,
        gumbel_tau: float = 0.1,
        dropout: float = 0.0
    ):
        super().__init__()
        
        self.connection_learner = ConnectionLearner(
            input_dim=input_dim,
            n_agents=n_agents,
            strong_sparsity=strong_sparsity,
            weak_sparsity=weak_sparsity,
            hidden_dim=input_dim,
            use_gumbel=True,
            gumbel_tau=gumbel_tau
        )
        
        self.hierarchical_gat = HierarchicalGAT(
            input_dim=input_dim,
            strong_dim=strong_dim,
            weak_dim=weak_dim,
            output_dim=output_dim,
            n_heads=n_heads,
            dropout=dropout
        )
        
        self.n_agents = n_agents
        
    def forward(
        self,
        x: torch.Tensor,
        training: bool = True
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        """
        Args:
            x: Input features [batch, n_agents, input_dim]
            training: Whether in training mode
        
        Returns:
            output: Aggregated features [batch, n_agents, output_dim]
            strong_adj: Strong connection matrix
            weak_adj: Weak connection matrix
            info: Dictionary with additional information (probs, etc.)
        """
        # Learn connections
        strong_adj, weak_adj, strong_probs, weak_probs = self.connection_learner(x, training)
        
        # Message passing
        output = self.hierarchical_gat(x, strong_adj, weak_adj)
        
        info = {
            'strong_probs': strong_probs,
            'weak_probs': weak_probs,
            'strong_density': strong_adj.mean(),
            'weak_density': weak_adj.mean()
        }
        
        return output, strong_adj, weak_adj, info
    
    def get_connection_stats(self) -> dict:
        """Get statistics about current connections."""
        return {
            'strong_sparsity_target': self.connection_learner.strong_sparsity,
            'weak_sparsity_target': self.connection_learner.weak_sparsity,
            'n_agents': self.n_agents
        }
