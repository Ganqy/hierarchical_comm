"""
Configuration for Hierarchical Communication Algorithm.
"""

import argparse


def get_config():
    """
    Get configuration parser for hierarchical communication.
    
    Includes:
    - Standard MAPPO hyperparameters
    - Hierarchical communication specific parameters
    """
    parser = argparse.ArgumentParser(
        description='Hierarchical Communication for MARL',
        formatter_class=argparse.RawDescriptionHelpFormatter
    )
    
    # Algorithm
    parser.add_argument('--algorithm_name', type=str, default='hierarchical_mappo',
                       help='Algorithm name')
    parser.add_argument('--experiment_name', type=str, default='hierarchical_test',
                       help='Experiment name for logging')
    
    # Environment
    parser.add_argument('--env_name', type=str, default='StarCraft2',
                       help='Environment name (StarCraft2, MAgent, etc.)')
    parser.add_argument('--scenario_name', type=str, default='3m',
                       help='Scenario name')
    parser.add_argument('--num_agents', type=int, default=3,
                       help='Number of agents')
    parser.add_argument('--episode_length', type=int, default=200,
                       help='Maximum episode length')
    
    # Training
    parser.add_argument('--seed', type=int, default=1,
                       help='Random seed')
    parser.add_argument('--cuda', action='store_true', default=True,
                       help='Use CUDA')
    parser.add_argument('--n_training_threads', type=int, default=1,
                       help='Number of training threads')
    parser.add_argument('--n_rollout_threads', type=int, default=8,
                       help='Number of parallel rollout threads')
    parser.add_argument('--num_env_steps', type=int, default=10000000,
                       help='Total environment steps to train')
    
    # Network architecture
    parser.add_argument('--hidden_size', type=int, default=64,
                       help='Hidden layer dimension')
    parser.add_argument('--layer_N', type=int, default=1,
                       help='Number of MLP layers')
    parser.add_argument('--recurrent_N', type=int, default=1,
                       help='Number of RNN layers')
    parser.add_argument('--use_ReLU', action='store_true', default=True,
                       help='Use ReLU activation')
    parser.add_argument('--use_orthogonal', action='store_true', default=True,
                       help='Use orthogonal initialization')
    parser.add_argument('--gain', type=float, default=0.01,
                       help='Gain for output layer')
    parser.add_argument('--use_feature_normalization', action='store_true', default=True,
                       help='Use layer normalization')
    
    # Hierarchical Communication Parameters (NEW)
    parser.add_argument('--use_hierarchical_comm', action='store_true', default=True,
                       help='Use hierarchical communication')
    parser.add_argument('--strong_sparsity', type=float, default=0.3,
                       help='Sparsity for strong connections (intra-group)')
    parser.add_argument('--weak_sparsity', type=float, default=0.1,
                       help='Sparsity for weak connections (inter-group)')
    parser.add_argument('--strong_dim', type=int, default=64,
                       help='Dimension for strong connection features')
    parser.add_argument('--weak_dim', type=int, default=32,
                       help='Dimension for weak connection features (compressed)')
    parser.add_argument('--comm_heads', type=int, default=4,
                       help='Number of attention heads for communication')
    parser.add_argument('--gumbel_tau', type=float, default=0.1,
                       help='Temperature for Gumbel-Sigmoid sampling')
    parser.add_argument('--comm_reg_coef', type=float, default=0.01,
                       help='Coefficient for communication regularization')
    
    # PPO hyperparameters
    parser.add_argument('--lr', type=float, default=5e-4,
                       help='Learning rate for actor')
    parser.add_argument('--critic_lr', type=float, default=5e-4,
                       help='Learning rate for critic')
    parser.add_argument('--opti_eps', type=float, default=1e-5,
                       help='Epsilon for optimizer')
    parser.add_argument('--weight_decay', type=float, default=0,
                       help='Weight decay')
    parser.add_argument('--ppo_epoch', type=int, default=15,
                       help='Number of PPO epochs per update')
    parser.add_argument('--num_mini_batch', type=int, default=1,
                       help='Number of mini-batches per update')
    parser.add_argument('--clip_param', type=float, default=0.2,
                       help='PPO clipping parameter')
    parser.add_argument('--value_loss_coef', type=float, default=1.0,
                       help='Value loss coefficient')
    parser.add_argument('--entropy_coef', type=float, default=0.01,
                       help='Entropy bonus coefficient')
    parser.add_argument('--max_grad_norm', type=float, default=10.0,
                       help='Max gradient norm for clipping')
    
    # GAE
    parser.add_argument('--use_gae', action='store_true', default=True,
                       help='Use GAE')
    parser.add_argument('--gamma', type=float, default=0.99,
                       help='Discount factor')
    parser.add_argument('--gae_lambda', type=float, default=0.95,
                       help='GAE lambda')
    
    # Value normalization
    parser.add_argument('--use_popart', action='store_true', default=False,
                       help='Use PopArt normalization')
    parser.add_argument('--use_valuenorm', action='store_true', default=True,
                       help='Use value normalization')
    
    # Masks and clipping
    parser.add_argument('--use_clipped_value_loss', action='store_true', default=True,
                       help='Use clipped value loss')
    parser.add_argument('--use_huber_loss', action='store_true', default=True,
                       help='Use Huber loss')
    parser.add_argument('--huber_delta', type=float, default=10.0,
                       help='Huber loss delta')
    parser.add_argument('--use_max_grad_norm', action='store_true', default=True,
                       help='Use max gradient norm clipping')
    parser.add_argument('--use_value_active_masks', action='store_true', default=True,
                       help='Mask inactive agents in value loss')
    parser.add_argument('--use_policy_active_masks', action='store_true', default=True,
                       help='Mask inactive agents in policy loss')
    
    # Data chunk for RNN
    parser.add_argument('--data_chunk_length', type=int, default=10,
                       help='Length of data chunks for RNN training')
    
    # Logging and saving
    parser.add_argument('--save_interval', type=int, default=100,
                       help='Save model every N episodes')
    parser.add_argument('--log_interval', type=int, default=10,
                       help='Log every N episodes')
    parser.add_argument('--use_wandb', action='store_true', default=False,
                       help='Use Weights & Biases logging')
    parser.add_argument('--user_name', type=str, default='user',
                       help='WandB user name')
    
    # Evaluation
    parser.add_argument('--use_eval', action='store_true', default=True,
                       help='Run evaluation during training')
    parser.add_argument('--eval_interval', type=int, default=50,
                       help='Evaluate every N episodes')
    parser.add_argument('--eval_episodes', type=int, default=32,
                       help='Number of evaluation episodes')
    
    # Learning rate decay
    parser.add_argument('--use_linear_lr_decay', action='store_true', default=False,
                       help='Use linear learning rate decay')
    
    # Model loading
    parser.add_argument('--model_dir', type=str, default=None,
                       help='Directory to load model from')
    
    # Ally features (for StarCraft2)
    parser.add_argument('--ally_features', type=int, default=8,
                       help='Number of ally features in centralized observation')
    
    return parser
