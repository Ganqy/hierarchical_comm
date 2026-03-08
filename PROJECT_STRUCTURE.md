# Project Structure

Complete file structure for the Hierarchical Communication project.

## Directory Tree

```
hierarchical_comm/
├── README.md                          # Main documentation
├── INSTALL.md                         # Installation guide
├── PAPER_WRITING_GUIDE.md             # Paper writing suggestions
├── CODE_ARCHITECTURE.md               # Code architecture guide
├── PROJECT_STRUCTURE.md               # This file
├── requirements.txt                   # Python dependencies
├── train.py                          # Main training script
│
├── algorithms/                        # Algorithm implementations
│   ├── __init__.py
│   │
│   ├── hierarchical_comm/             # Main algorithm
│   │   ├── __init__.py
│   │   │
│   │   ├── algorithm/                 # Network architectures
│   │   │   ├── __init__.py
│   │   │   ├── actor_critic.py       # Actor & HierarchicalCritic
│   │   │   └── hierarchical_policy.py # Policy wrapper
│   │   │
│   │   └── hierarchical_mappo.py     # Training algorithm
│   │
│   └── utils/                         # Utility modules
│       ├── __init__.py
│       ├── communication_module.py   # Core: Strong/Weak connections ⭐
│       ├── shared_buffer.py          # Replay buffer
│       ├── util.py                   # Helper functions
│       ├── distributions.py          # Action distributions
│       └── act.py                    # Action layer
│
├── config/                            # Configuration
│   ├── __init__.py
│   └── hierarchical_config.py        # All hyperparameters
│
├── runner/                             # Training runner
│   ├── __init__.py
│   └── hierarchical_runner.py        # Training loop
│
└── scripts/                            # Training and analysis scripts
    ├── train_3m.sh                   # Train on 3m scenario
    ├── train_8m.sh                   # Train on 8m scenario
    ├── train_3s5z.sh                # Train on 3s5z scenario
    ├── train_large_scale.sh         # Train on 27m_vs_30m
    └── analyze_communication.py     # Communication analysis tool
```

## Key Files Description

### Core Implementation

| File | Purpose | Key Classes/Functions |
|------|---------|---------------------|
| `communication_module.py` | **Dual-mode communication** | `ConnectionLearner`, `HierarchicalGAT`, `HierarchicalCommunication` |
| `actor_critic.py` | Network architectures | `Actor`, `HierarchicalCritic` |
| `hierarchical_policy.py` | Policy wrapper | `HierarchicalPolicy` |
| `hierarchical_mappo.py` | Training algorithm | `HierarchicalMAPPO`, `cal_comm_regularization` |

### Training Infrastructure

| File | Purpose | Key Classes/Functions |
|------|---------|---------------------|
| `shared_buffer.py` | Data storage | `SharedReplayBuffer`, `compute_returns` |
| `hierarchical_runner.py` | Training loop | `HierarchicalRunner`, `collect_episodes` |
| `hierarchical_config.py` | Configuration | `get_config()` |
| `train.py` | Entry point | `main()`, `make_env()` |

### Utilities

| File | Purpose |
|------|---------|
| `util.py` | Helper functions, MLP, RNN, PopArt |
| `distributions.py` | Categorical, Gaussian, Bernoulli distributions |
| `act.py` | Action layer for different action spaces |

### Scripts

| File | Purpose | Usage |
|------|---------|-------|
| `train_3m.sh` | Train on easy scenario | `bash scripts/train_3m.sh` |
| `train_8m.sh` | Train on medium scenario | `bash scripts/train_8m.sh` |
| `train_3s5z.sh` | Train on heterogeneous | `bash scripts/train_3s5z.sh` |
| `train_large_scale.sh` | Train on 27 agents | `bash scripts/train_large_scale.sh` |
| `analyze_communication.py` | Visualize connections | `python scripts/analyze_communication.py --model_path ...` |

### Documentation

| File | Purpose | Target Audience |
|------|---------|-----------------|
| `README.md` | Overview, usage, key features | Users |
| `INSTALL.md` | Setup instructions | New users |
| `CODE_ARCHITECTURE.md` | Code structure, extending | Developers |
| `PAPER_WRITING_GUIDE.md` | Paper structure, experiments | Researchers |
| `PROJECT_STRUCTURE.md` | File organization | Everyone |

## Module Dependencies

```
train.py
  └─► hierarchical_config.py
  └─► HierarchicalPolicy
        └─► Actor
              └─► MLPBase, RNNLayer, ACTLayer
        └─► HierarchicalCritic
              └─► MLPBase, RNNLayer
              └─► HierarchicalCommunication
                    └─► ConnectionLearner
                    └─► HierarchicalGAT
  └─► SharedReplayBuffer
  └─► HierarchicalMAPPO
  └─► HierarchicalRunner
        └─► (uses all above)
```

## Critical Code Paths

### 1. Forward Pass (Critic with Communication)

```
HierarchicalCritic.forward(cent_obs, rnn_states, masks)
  ├─► base = MLPBase(features)              # [batch, n_agents, hidden]
  ├─► features, rnn_states = RNN(base)      # Temporal processing
  ├─► comm_out, strong_adj, weak_adj, info = 
  │   HierarchicalCommunication(features)
  │     ├─► strong_adj, weak_adj = ConnectionLearner(features)
  │     │     ├─► encoded = encoder(features)
  │     │     ├─► strong_logits = strong_link_predictor(encoded)
  │     │     ├─► weak_logits = weak_link_predictor(encoded)
  │     │     └─► gumbel_sigmoid sampling
  │     └─► output = HierarchicalGAT(features, strong_adj, weak_adj)
  │         ├─► strong_attn = multi_head_attention(features, strong_adj)
  │         ├─► weak_compressed = compress(features)
  │         ├─► weak_attn = multi_head_attention(weak_compressed, weak_adj)
  │         └─► output = project(concat(strong_attn, weak_attn))
  └─► values = v_out(comm_out)
```

### 2. Training Update

```
HierarchicalMAPPO.ppo_update(sample)
  ├─► policy.evaluate_actions(...)
  │     ├─► actor.evaluate_actions(obs, ...) → log_probs, entropy
  │     └─► critic.forward(cent_obs, ...) → values, _, comm_info
  ├─► Compute PPO loss
  │     ├─► importance_ratio = exp(new_log_prob - old_log_prob)
  │     ├─► surrogate1 = ratio * advantage
  │     ├─► surrogate2 = clip(ratio) * advantage
  │     └─► policy_loss = -min(surrogate1, surrogate2)
  ├─► Compute value loss (with clipping)
  ├─► Compute communication regularization
  │     ├─► sparsity_loss = -(p*log(p) + (1-p)*log(1-p))
  │     └─► entropy_bonus = -p*log(p)
  └─► Backward pass and optimize
```

### 3. Environment Interaction

```
HierarchicalRunner.collect_episodes()
  ├─► for step in episode_length:
  │     ├─► obs = env.get_obs()
  │     ├─► cent_obs = env.get_state()
  │     ├─► policy.get_actions(cent_obs, obs, ...)
  │     │     ├─► actor.get_actions(obs) → actions, log_probs
  │     │     └─► critic.get_values(cent_obs) → values, comm_info
  │     ├─► actions, rewards, dones, _ = env.step(actions)
  │     └─► buffer.insert(obs, cent_obs, actions, ..., comm_info)
  ├─► buffer.compute_returns(next_values)
  └─► trainer.train(buffer)
```

## Configuration Flow

```
Command Line Args
       ↓
get_config() → argparse.Namespace
       ↓
main() distributes to:
  ├─► make_env(args)
  ├─► HierarchicalPolicy(args, ...)
  ├─► SharedReplayBuffer(args, ...)
  ├─► HierarchicalMAPPO(args, ...)
  └─► HierarchicalRunner(args, ...)
```

## Hyperparameter Categories

### Communication Parameters (Novel)
```python
strong_sparsity = 0.3      # Intra-group connections
weak_sparsity = 0.1        # Inter-group connections
strong_dim = 64            # Full feature dimension
weak_dim = 32              # Compressed dimension
comm_heads = 4             # Attention heads
gumbel_tau = 0.1           # Sampling temperature
comm_reg_coef = 0.01       # Regularization strength
```

### Standard MAPPO Parameters
```python
lr = 5e-4                  # Learning rate
clip_param = 0.2           # PPO clip
ppo_epoch = 15             # PPO epochs
entropy_coef = 0.01        # Entropy bonus
gamma = 0.99               # Discount factor
gae_lambda = 0.95          # GAE parameter
```

### Network Architecture
```python
hidden_size = 64           # Hidden layer size
layer_N = 1                # Number of layers
recurrent_N = 1            # RNN layers
use_ReLU = True            # Activation function
use_orthogonal = True      # Initialization
```

## File Size Summary

| Category | Files | Est. Lines | Purpose |
|----------|-------|------------|---------|
| Core Algorithm | 4 | ~1200 | Main implementation ⭐ |
| Training Infra | 3 | ~800 | Runner, buffer, config |
| Utilities | 4 | ~600 | Helpers, distributions |
| Scripts | 5 | ~400 | Training & analysis |
| Documentation | 5 | ~1500 | Guides & README |
| **Total** | **21** | **~4500** | **Complete system** |

## Version Control Recommendations

```bash
# Initialize git
git init
git add README.md requirements.txt
git commit -m "Initial commit"

# Add core code
git add algorithms/
git commit -m "Add hierarchical communication implementation"

# Add training infrastructure
git add config/ runner/ train.py
git commit -m "Add training pipeline"

# Add scripts
git add scripts/
git commit -m "Add training scripts and analysis tools"

# Add documentation
git add *.md
git commit -m "Add comprehensive documentation"
```

## Testing Checklist

Before running experiments, verify:

- [ ] `python -c "from smac.env import StarCraft2Env"` works
- [ ] `python train.py --help` shows all arguments
- [ ] `python train.py --scenario_name 3m --num_env_steps 1000` runs without errors
- [ ] Connection matrices have expected sparsity (~30% strong, ~10% weak)
- [ ] Gradients flow to connection predictors
- [ ] Model saves and loads correctly
- [ ] Analysis script can visualize connections

## Extension Points

To add new features:

1. **New Environment**: Modify `make_env()` in `train.py`
2. **New Connection Type**: Extend `ConnectionLearner`
3. **New Aggregation**: Extend `HierarchicalGAT`
4. **New Loss**: Add to `HierarchicalMAPPO.cal_custom_loss()`
5. **New Analysis**: Extend `scripts/analyze_communication.py`

## Known Limitations

1. **O(n²) complexity** from adjacency matrix
2. **CTDE only** - requires centralized training
3. **SMAC only** - other environments need wrappers
4. **Single GPU** - multi-GPU not implemented

## Future Enhancements

- [ ] Sparse attention (O(n log n) complexity)
- [ ] Decentralized training support
- [ ] More environment wrappers (MAgent, GRF)
- [ ] Multi-GPU distributed training
- [ ] Curriculum learning integration
- [ ] Hierarchical grouping (groups of groups)

## Support

For questions about specific files:
- Core algorithm → See `CODE_ARCHITECTURE.md`
- Paper writing → See `PAPER_WRITING_GUIDE.md`
- Installation → See `INSTALL.md`
- General usage → See `README.md`
