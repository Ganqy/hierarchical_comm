"""
Analyze learned communication structure.

This script loads a trained model and visualizes:
1. Strong connection adjacency matrix
2. Weak connection adjacency matrix
3. Group structure over time
4. Connection statistics
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import argparse
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

from config.hierarchical_config import get_config
from hierarchical_comm.algorithms.hierarchical_comm.algorithm.hierarchical_policy import HierarchicalPolicy
from train import make_env, DummyEnv


def analyze_connections(model_path, env, args, num_episodes=10):
    """Analyze learned communication connections."""
    
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")
    
    # Create policy
    from gym import spaces
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(env.obs_dim,))
    cent_obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(env.state_dim,))
    act_space = spaces.Discrete(env.action_dim)
    
    policy = HierarchicalPolicy(args, obs_space, cent_obs_space, act_space, args.num_agents, device)
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    policy.critic.load_state_dict(checkpoint['critic'])
    policy.prep_rollout()
    
    strong_mats = []
    weak_mats = []
    strong_densities = []
    weak_densities = []
    
    for ep in range(num_episodes):
        obs = env.reset()
        done = False
        step = 0
        
        while not done and step < args.episode_length:
            cent_obs = env.get_state()
            
            # Get critic features and connections
            cent_obs_tensor = torch.from_numpy(cent_obs).float().to(device)
            batch_size = cent_obs_tensor.shape[0]
            
            # Extract features
            features = policy.critic.base(cent_obs_tensor.view(-1, cent_obs_tensor.shape[-1]))
            features = features.view(batch_size, args.num_agents, -1)
            
            # Get connections
            with torch.no_grad():
                strong_adj, weak_adj, strong_probs, weak_probs = \
                    policy.critic.comm_module.connection_learner(features, training=False)
            
            strong_mats.append(strong_adj.cpu().numpy())
            weak_mats.append(weak_adj.cpu().numpy())
            strong_densities.append(strong_adj.mean().item())
            weak_densities.append(weak_adj.mean().item())
            
            # Random action for next step
            actions = np.random.randint(0, env.action_dim, size=(batch_size, args.num_agents))
            obs, rewards, dones, infos = env.step(actions)
            
            if dones[0]:
                done = True
            step += 1
    
    return np.array(strong_mats), np.array(weak_mats), strong_densities, weak_densities


def visualize_connections(strong_mats, weak_mats, strong_densities, weak_densities, save_dir):
    """Visualize communication structure."""
    
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Average connection matrices
    strong_avg = strong_mats.mean(axis=0).mean(axis=0)  # Average over episodes and batch
    weak_avg = weak_mats.mean(axis=0).mean(axis=0)
    
    # Plot connection matrices
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    # Strong connections
    sns.heatmap(strong_avg, annot=False, cmap='Blues', ax=axes[0], cbar=True)
    axes[0].set_title(f'Strong Connections (Avg Density: {strong_avg.mean():.3f})')
    axes[0].set_xlabel('To Agent')
    axes[0].set_ylabel('From Agent')
    
    # Weak connections
    sns.heatmap(weak_avg, annot=False, cmap='Oranges', ax=axes[1], cbar=True)
    axes[1].set_title(f'Weak Connections (Avg Density: {weak_avg.mean():.3f})')
    axes[1].set_xlabel('To Agent')
    axes[1].set_ylabel('From Agent')
    
    plt.tight_layout()
    plt.savefig(save_dir / 'connection_matrices.png', dpi=150)
    print(f"Saved connection matrices to {save_dir / 'connection_matrices.png'}")
    
    # Plot density over time
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(strong_densities, label='Strong Density', color='blue', alpha=0.7)
    ax.plot(weak_densities, label='Weak Density', color='orange', alpha=0.7)
    ax.set_xlabel('Time Step')
    ax.set_ylabel('Connection Density')
    ax.set_title('Connection Density Over Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'density_over_time.png', dpi=150)
    print(f"Saved density plot to {save_dir / 'density_over_time.png'}")
    
    # Group analysis
    n_agents = strong_avg.shape[0]
    
    # Detect groups from strong connections (connected components)
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import connected_components
    
    strong_binary = (strong_avg > 0.5).astype(int)
    graph = csr_matrix(strong_binary)
    n_groups, labels = connected_components(graph, directed=False, return_labels=True)
    
    print(f"\nGroup Analysis:")
    print(f"  Detected {n_groups} groups from strong connections")
    for g in range(n_groups):
        members = np.where(labels == g)[0]
        print(f"    Group {g}: Agents {list(members)}")
    
    # Plot group structure
    fig, ax = plt.subplots(figsize=(10, 8))
    
    # Create combined adjacency matrix
    combined = strong_avg + weak_avg * 0.5
    
    # Sort by group
    sorted_indices = np.argsort(labels)
    combined_sorted = combined[sorted_indices][:, sorted_indices]
    
    sns.heatmap(combined_sorted, annot=False, cmap='viridis', ax=ax, cbar=True)
    ax.set_title('Combined Communication Structure (Sorted by Groups)')
    ax.set_xlabel('Agent (sorted by group)')
    ax.set_ylabel('Agent (sorted by group)')
    
    # Add group boundaries
    group_boundaries = np.cumsum([np.sum(labels == g) for g in range(n_groups)])[:-1]
    for boundary in group_boundaries:
        ax.axhline(boundary, color='red', linewidth=2)
        ax.axvline(boundary, color='red', linewidth=2)
    
    plt.tight_layout()
    plt.savefig(save_dir / 'group_structure.png', dpi=150)
    print(f"Saved group structure to {save_dir / 'group_structure.png'}")
    
    # Statistics
    print(f"\nConnection Statistics:")
    print(f"  Strong connections:")
    print(f"    Mean density: {np.mean(strong_densities):.4f}")
    print(f"    Std density: {np.std(strong_densities):.4f}")
    print(f"  Weak connections:")
    print(f"    Mean density: {np.mean(weak_densities):.4f}")
    print(f"    Std density: {np.std(weak_densities):.4f}")
    print(f"  Total connections per agent:")
    print(f"    Strong: {strong_avg.sum(axis=1).mean():.2f}")
    print(f"    Weak: {weak_avg.sum(axis=1).mean():.2f}")


def main():
    parser = argparse.ArgumentParser(description='Analyze learned communication structure')
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--save_dir', type=str, default='./analysis',
                       help='Directory to save visualizations')
    parser.add_argument('--num_episodes', type=int, default=10,
                       help='Number of episodes to analyze')
    parser.add_argument('--env_name', type=str, default='StarCraft2',
                       help='Environment name')
    parser.add_argument('--scenario_name', type=str, default='3m',
                       help='Scenario name')
    parser.add_argument('--num_agents', type=int, default=3,
                       help='Number of agents')
    
    # Add base config arguments
    base_parser = get_config()
    args, unknown = parser.parse_known_args()
    base_args = base_parser.parse_args(unknown)
    
    # Combine args
    for key, value in vars(base_args).items():
        if not hasattr(args, key):
            setattr(args, key, value)
    
    print(f"Analyzing model: {args.model_path}")
    print(f"Environment: {args.env_name} - {args.scenario_name}")
    
    # Create environment
    try:
        env = make_env(args)
    except:
        print("Using dummy environment")
        env = DummyEnv(args)
    
    # Analyze
    strong_mats, weak_mats, strong_dens, weak_dens = analyze_connections(
        args.model_path, env, args, args.num_episodes
    )
    
    # Visualize
    visualize_connections(strong_mats, weak_mats, strong_dens, weak_dens, args.save_dir)
    
    print(f"\nAnalysis complete! Results saved to {args.save_dir}")


if __name__ == "__main__":
    main()
