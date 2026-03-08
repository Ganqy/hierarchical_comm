# Code Architecture Guide

This document provides a detailed guide to understanding and extending the Hierarchical Communication codebase.

## Overall Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        train.py (Entry Point)                    │
│  - Parse arguments                                               │
│  - Create environment, policy, buffer, trainer, runner          │
│  - Launch training loop                                         │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
┌─────────────────────────────────────────────────────────────────┐
│              HierarchicalRunner (runner/hierarchical_runner.py) │
│  - Environment interaction loop                                  │
│  - Data collection (rollouts)                                    │
│  - Training coordination                                         │
│  - Evaluation and logging                                        │
└─────────────────────────────────────────────────────────────────┘
                              │
              ┌───────────────┼───────────────┐
              ▼               ▼               ▼
    ┌─────────────────┐ ┌──────────────┐ ┌──────────────┐
    │     Policy      │ │   Buffer     │ │   Trainer    │
    │ (HierarchicalPolicy)│(SharedReplayBuffer)│(HierarchicalMAPPO)│
    └─────────────────┘ └──────────────┘ └──────────────┘
```

## Core Components

### 1. Communication Module

**File:** `algorithms/utils/communication_module.py`

**Classes:**

#### `ConnectionLearner`
- **Purpose**: Learns strong and weak connection matrices
- **Key Methods**:
  - `forward(features, training)`: 
    - Encodes agent features
    - Predicts connection probabilities
    - Samples discrete connections using Gumbel-Sigmoid
    - Ensures self-connections and removes redundancy

```python
# Usage example:
learner = ConnectionLearner(
    input_dim=64,
    n_agents=8,
    strong_sparsity=0.3,
    weak_sparsity=0.1
)
strong_adj, weak_adj, probs = learner(features, training=True)
```

#### `HierarchicalGAT`
- **Purpose**: Aggregates information using graph attention
- **Key Methods**:
  - `forward(x, strong_adj, weak_adj)`:
    - Processes strong connections with full features
    - Compresses features for weak connections
    - Multi-head attention for both paths
    - Concatenates and projects output

#### `HierarchicalCommunication`
- **Purpose**: Complete communication module
- **Composes**: ConnectionLearner + HierarchicalGAT
- **Returns**: Aggregated features + connection info

### 2. Actor-Critic Networks

**File:** `algorithms/hierarchical_comm/algorithm/actor_critic.py`

#### `Actor`
- **Decentralized execution**
- Only uses local observations
- Standard MLP + RNN architecture
- Outputs action distributions

**Flow:**
```
obs → MLPBase → RNN → ACTLayer → actions, log_probs
```

#### `HierarchicalCritic`
- **Centralized training**
- Uses hierarchical communication
- Processes all agents' observations

**Flow:**
```
cent_obs → MLPBase → RNN → HierarchicalCommunication → Value
                              ↓
                    (strong_adj, weak_adj learned)
```

### 3. Policy Wrapper

**File:** `algorithms/hierarchical_comm/algorithm/hierarchical_policy.py`

#### `HierarchicalPolicy`
- Combines Actor and HierarchicalCritic
- Manages optimizers
- Provides unified interface for training/inference

**Key Methods:**
- `get_actions()`: For training (returns values + actions + comm_info)
- `act()`: For execution (returns only actions)
- `evaluate_actions()`: For PPO update (returns values + log_probs + entropy)

### 4. Training Algorithm

**File:** `algorithms/hierarchical_comm/hierarchical_mappo.py`

#### `HierarchicalMAPPO`
- Extends standard MAPPO with communication regularization
- **Key Methods**:
  - `cal_value_loss()`: Clipped value loss with normalization
  - `cal_comm_regularization()`: Sparsity regularization for connections
  - `ppo_update()`: Single update step
  - `train()`: Full training loop with multiple PPO epochs

**Communication Regularization:**
```python
# Encourages binary connections
sparsity_loss = -(p * log(p) + (1-p) * log(1-p))
entropy_bonus = -p * log(p)  # Exploration
comm_loss = λ * sparsity_loss - η * entropy_bonus
```

### 5. Replay Buffer

**File:** `algorithms/utils/shared_buffer.py`

#### `SharedReplayBuffer`
- Stores trajectories from parallel environments
- Supports recurrent policies
- Implements GAE for advantage estimation
- **Key Methods**:
  - `insert()`: Add new transition
  - `compute_returns()`: Compute GAE returns
  - `recurrent_generator()`: Generate mini-batches for RNN training

## Data Flow

### Training Step

```
1. Collect Trajectories
   ┌─────────────────────────────────────┐
   │ for step in episode_length:         │
   │   obs = env.get_obs()               │
   │   cent_obs = env.get_state()        │
   │   values, actions, comm_info =      │
   │       policy.get_actions(obs, ...)    │
   │   next_obs, rewards, dones =          │
   │       env.step(actions)             │
   │   buffer.insert(...)                │
   └─────────────────────────────────────┘

2. Compute Returns
   buffer.compute_returns(next_values)

3. Training Update
   ┌─────────────────────────────────────┐
   │ for epoch in ppo_epochs:            │
   │   for batch in buffer.generator():   │
   │       values, log_probs, entropy,   │
   │           comm_info = policy.        │
   │           evaluate_actions(...)      │
   │       loss = policy_loss +           │
   │           value_loss + comm_loss      │
   │       loss.backward()                │
   │       optimizer.step()               │
   └─────────────────────────────────────┘
```

## Configuration

**File:** `config/hierarchical_config.py`

**Key Parameters:**

```python
# Hierarchical Communication
strong_sparsity = 0.3      # Fraction of strong connections per agent
weak_sparsity = 0.1        # Fraction of weak connections per agent
strong_dim = 64            # Feature dimension for strong connections
weak_dim = 32              # Feature dimension for weak connections (compressed)
comm_heads = 4             # Attention heads in GAT
gumbel_tau = 0.1           # Temperature for Gumbel sampling
comm_reg_coef = 0.01       # Communication regularization coefficient

# PPO
lr = 5e-4                  # Learning rate
clip_param = 0.2           # PPO clipping
ppo_epoch = 15             # PPO epochs per update
entropy_coef = 0.01        # Entropy bonus
```

## Extending the Code

### 1. Adding New Environments

```python
# In train.py, modify make_env():
if args.env_name == 'MyEnv':
    from my_env import MyEnvironment
    env = MyEnvironment(...)
    args.num_agents = env.n_agents
    args.episode_length = env.max_steps
    return env
```

### 2. Modifying Communication Architecture

```python
# In communication_module.py, extend HierarchicalGAT:
class MyCustomGAT(HierarchicalGAT):
    def __init__(self, ...):
        super().__init__(...)
        # Add custom layers
        self.my_layer = nn.Linear(...)
    
    def forward(self, x, strong_adj, weak_adj):
        # Custom forward pass
        output = super().forward(x, strong_adj, weak_adj)
        return self.my_layer(output)
```

### 3. Adding New Connection Types

```python
# In ConnectionLearner:
def __init__(self, ...):
    # Add third connection type
    self.medium_link_predictor = nn.Linear(hidden_dim, n_agents)

def forward(self, x, training=True):
    # Predict all three types
    strong_logits = self.strong_link_predictor(encoded)
    medium_logits = self.medium_link_predictor(encoded)
    weak_logits = self.weak_link_predictor(encoded)
    
    # Sample all three
    strong_adj = gumbel_sigmoid(strong_logits)
    medium_adj = gumbel_sigmoid(medium_logits)
    weak_adj = gumbel_sigmoid(weak_logits)
    
    # Ensure mutual exclusivity
    medium_adj = medium_adj * (1 - strong_adj)
    weak_adj = weak_adj * (1 - strong_adj) * (1 - medium_adj)
    
    return strong_adj, medium_adj, weak_adj, ...
```

### 4. Custom Loss Functions

```python
# In hierarchical_mappo.py:
def cal_custom_loss(self, comm_info):
    # Your custom loss
    custom_loss = my_loss_function(comm_info)
    return custom_loss

def ppo_update(self, sample, update_actor=True):
    # Add to total loss
    comm_loss = self.cal_comm_regularization(comm_info)
    custom_loss = self.cal_custom_loss(comm_info)
    critic_loss = value_loss + comm_loss + custom_loss
```

### 5. Different Compression Strategies

```python
# In HierarchicalGAT, modify compression:
def __init__(self, ...):
    # Option 1: Learned MLP compression
    self.weak_compress = nn.Sequential(
        nn.Linear(input_dim, weak_dim),
        nn.ReLU(),
        nn.LayerNorm(weak_dim)
    )
    
    # Option 2: Pooling-based compression
    self.weak_compress = nn.AdaptiveAvgPool1d(weak_dim)
    
    # Option 3: PCA-like compression (fixed projection)
    self.register_buffer('projection_matrix', 
                         torch.randn(input_dim, weak_dim))
```

## Debugging Tips

### 1. Check Connection Densities

```python
# In your training loop:
print(f"Strong density: {comm_info['strong_density']:.3f}")
print(f"Weak density: {comm_info['weak_density']:.3f}")

# Visualize matrices:
import matplotlib.pyplot as plt
plt.imshow(strong_adj[0].cpu().numpy())
plt.show()
```

### 2. Monitor Gradient Flow

```python
# In ppo_update, add:
for name, param in self.policy.critic.named_parameters():
    if param.grad is not None:
        print(f"{name}: grad_norm = {param.grad.norm():.3f}")
```

### 3. Verify Communication is Working

```python
# Check if connections are changing:
strong_adj_1, _, _, _ = policy.critic.comm_module(features, training=True)
strong_adj_2, _, _, _ = policy.critic.comm_module(features, training=True)
print(f"Connection difference: {(strong_adj_1 - strong_adj_2).abs().mean():.3f}")
```

### 4. Profile Performance

```python
import time

start = time.time()
output, strong_adj, weak_adj, info = comm_module(features)
torch.cuda.synchronize()
print(f"Forward pass: {(time.time() - start)*1000:.2f}ms")
```

## Common Modifications

### 1. Use Different Base Architectures

```python
# In actor_critic.py, replace MLPBase:
class TransformerBase(nn.Module):
    def __init__(self, args, obs_shape):
        # Use Transformer encoder instead of MLP
        self.transformer = nn.TransformerEncoder(...)
```

### 2. Add Curriculum Learning

```python
# In runner:
if episode % 100 == 0 and episode > 0:
    # Increase difficulty
    env.set_difficulty(min(1.0, episode / 1000))
```

### 3. Multi-Task Learning

```python
# Train on multiple maps:
maps = ['3m', '8m', '3s5z']
for map_name in maps:
    args.scenario_name = map_name
    env = make_env(args)
    # Train for some episodes
```

## Testing

### Unit Tests

```python
# tests/test_communication.py
def test_connection_learner():
    learner = ConnectionLearner(64, 8, 0.3, 0.1)
    features = torch.randn(4, 8, 64)  # batch=4, agents=8, dim=64
    
    strong_adj, weak_adj, _, _ = learner(features, training=True)
    
    assert strong_adj.shape == (4, 8, 8)
    assert weak_adj.shape == (4, 8, 8)
    assert (strong_adj >= 0).all() and (strong_adj <= 1).all()
    
    # Check self-connections
    assert (strong_adj.diagonal(dim1=1, dim2=2) == 1).all()

def test_hierarchical_gat():
    gat = HierarchicalGAT(64, 64, 32, 64, n_heads=4)
    x = torch.randn(2, 8, 64)
    strong_adj = torch.eye(8).unsqueeze(0).expand(2, -1, -1)
    weak_adj = torch.zeros(2, 8, 8)
    
    output = gat(x, strong_adj, weak_adj)
    assert output.shape == (2, 8, 64)
```

Run tests:
```bash
pytest tests/
```

## Performance Optimization

### 1. Mixed Precision Training

```python
from torch.cuda.amp import autocast, GradScaler

scaler = GradScaler()

# In training loop:
with autocast():
    values, log_probs, entropy, comm_info = policy.evaluate_actions(...)
    loss = compute_loss(...)

scaler.scale(loss).backward()
scaler.step(optimizer)
scaler.update()
```

### 2. Distributed Training

```python
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

# Initialize
dist.init_process_group(backend='nccl')

# Wrap policy
policy.actor = DistributedDataParallel(policy.actor)
policy.critic = DistributedDataParallel(policy.critic)
```

### 3. JIT Compilation

```python
# Compile communication module for speed
comm_module = torch.jit.script(comm_module)
```

## References

- GTDE Paper: [AAAI 2025]
- CommFormer Paper: [ICLR 2024]
- MAPPO Paper: [NeurIPS 2022]
- SMAC Paper: [arXiv 2019]

## Support

For questions about the codebase:
1. Check this architecture guide
2. Read the paper writing guide
3. Open an issue on GitHub
4. Contact the authors
