"""
Main training script for Hierarchical Communication algorithm.

This script trains a multi-agent policy with hierarchical communication:
- Strong connections: Intra-group detailed information sharing
- Weak connections: Inter-group compressed key information sharing

Usage:
    python train.py --env_name StarCraft2 --scenario_name 3m --num_agents 3
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config.hierarchical_config import get_config
from hierarchical_comm.algorithms.hierarchical_comm.algorithm.hierarchical_policy import HierarchicalPolicy
from hierarchical_comm.algorithms.hierarchical_comm.hierarchical_mappo import HierarchicalMAPPO
from hierarchical_comm.algorithms.utils.shared_buffer import SharedReplayBuffer
from runner.hierarchical_runner import HierarchicalRunner


def make_env(args):
    """
    Create environment based on args.
    
    Currently supported:
    - StarCraft2 (SMAC): Cooperative multi-agent combat scenarios
    """
    if args.env_name == 'StarCraft2':
        try:
            from smac.env import StarCraft2Env
            env = StarCraft2Env(
                map_name=args.scenario_name,
                difficulty='7',
                game_version='4.10',
                seed=args.seed,
                continuing_episode=False,
                obs_all_health=True,
                obs_own_health=True,
                obs_last_action=False,
                obs_pathing_grid=False,
                obs_terrain_height=False,
                obs_instead_of_state=False,
                obs_timestep_number=False,
                reward_death_value=10,
                reward_win=200,
                reward_defeat=0,
                reward_negative_scale=0.5,
                reward_scale=True,
                reward_scale_rate=20,
                replay_dir="",
                heuristic_ai=False,
                heuristic_rest=False,
                debug=False
            )
            
            # Get environment info
            args.num_agents = env.n_agents
            args.episode_length = env.episode_limit
            
            # Update ally features for centralized observation
            args.ally_features = env.get_ally_num_features()
            
            return env
        except ImportError:
            print("Warning: SMAC not installed. Install with: pip install git+https://github.com/oxwhirl/smac.git")
            print("Using dummy environment for testing...")
            return DummyEnv(args)
    else:
        raise NotImplementedError(f"Environment {args.env_name} not implemented")


class DummyEnv:
    """Dummy environment for testing without SMAC."""
    
    def __init__(self, args):
        self.args = args
        self.n_agents = args.num_agents
        self.episode_limit = args.episode_length
        self.obs_dim = 42
        self.state_dim = self.obs_dim * self.n_agents
        self.action_dim = 9
        
    def reset(self):
        return np.random.randn(self.args.n_rollout_threads, self.n_agents, self.obs_dim).astype(np.float32)
    
    def get_obs(self):
        return np.random.randn(self.args.n_rollout_threads, self.n_agents, self.obs_dim).astype(np.float32)
    
    def get_state(self):
        return np.random.randn(self.args.n_rollout_threads, self.n_agents, self.state_dim).astype(np.float32)
    
    def step(self, actions):
        obs = self.get_obs()
        rewards = np.random.randn(self.args.n_rollout_threads, self.n_agents, 1).astype(np.float32)
        dones = np.zeros(self.args.n_rollout_threads, dtype=bool)
        if np.random.rand() < 0.01:
            dones[0] = True
        infos = [{} for _ in range(self.args.n_rollout_threads)]
        return obs, rewards, dones, infos
    
    def close(self):
        pass
    
    def get_env_info(self):
        return {
            'n_agents': self.n_agents,
            'obs_shape': self.obs_dim,
            'state_shape': self.state_dim,
            'n_actions': self.action_dim,
            'episode_limit': self.episode_limit
        }


def main(args):
    """Main training function."""
    
    # Set random seeds
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    
    # Device setup
    if args.cuda and torch.cuda.is_available():
        device = torch.device("cuda:0")
        torch.cuda.manual_seed(args.seed)
    else:
        device = torch.device("cpu")
    
    print(f"{'='*60}")
    print(f"Hierarchical Communication Training")
    print(f"{'='*60}")
    print(f"Environment: {args.env_name}")
    print(f"Scenario: {args.scenario_name}")
    print(f"Number of agents: {args.num_agents}")
    print(f"Device: {device}")
    print(f"\nHierarchical Communication Parameters:")
    print(f"  Strong sparsity: {args.strong_sparsity}")
    print(f"  Weak sparsity: {args.weak_sparsity}")
    print(f"  Strong dim: {args.strong_dim}")
    print(f"  Weak dim: {args.weak_dim}")
    print(f"  Comm heads: {args.comm_heads}")
    print(f"  Gumbel tau: {args.gumbel_tau}")
    print(f"{'='*60}\n")
    
    # Create environment
    env = make_env(args)
    env_info = env.get_env_info() if hasattr(env, 'get_env_info') else {
        'n_agents': args.num_agents,
        'obs_shape': 42,
        'state_shape': 42 * args.num_agents,
        'n_actions': 9,
        'episode_limit': args.episode_length
    }
    
    # Create observation and action space representations
    from gym import spaces
    obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(env_info['obs_shape'],))
    cent_obs_space = spaces.Box(low=-np.inf, high=np.inf, shape=(env_info['state_shape'],))
    act_space = spaces.Discrete(env_info['n_actions'])
    
    # Create policy
    policy = HierarchicalPolicy(args, obs_space, cent_obs_space, act_space, args.num_agents, device)
    
    # Create replay buffer
    buffer = SharedReplayBuffer(args, args.num_agents, obs_space, cent_obs_space, act_space)
    
    # Create trainer
    trainer = HierarchicalMAPPO(args, policy, device)
    
    # Create runner
    runner = HierarchicalRunner(args, env, policy, buffer, trainer, device)
    
    # Load model if specified
    if args.model_dir is not None:
        policy.load(args.model_dir)
        print(f"Loaded model from {args.model_dir}")
    
    # Initialize wandb if enabled
    if args.use_wandb:
        try:
            import wandb
            wandb.init(
                project="hierarchical-comm",
                name=args.experiment_name,
                config=vars(args),
                entity=args.user_name
            )
            print("Weights & Biases logging enabled")
        except ImportError:
            print("Warning: wandb not installed. Install with: pip install wandb")
            args.use_wandb = False
    
    # Create results directory
    results_dir = Path(f"./results/{args.experiment_name}")
    results_dir.mkdir(parents=True, exist_ok=True)
    
    # Save config
    with open(results_dir / 'config.txt', 'w') as f:
        for key, value in vars(args).items():
            f.write(f"{key}: {value}\n")
    
    # Run training
    try:
        runner.run()
    except KeyboardInterrupt:
        print("\nTraining interrupted by user")
    finally:
        # Save final model
        runner.save_model()
        env.close()
        print("\nTraining completed!")


if __name__ == "__main__":
    parser = get_config()
    args = parser.parse_args()
    
    main(args)
