# Installation Guide

This guide provides detailed instructions for setting up the environment to run the Hierarchical Communication algorithm.

## Quick Start

```bash
# 1. Clone the repository
cd hierarchical_comm

# 2. Install Python dependencies
pip install -r requirements.txt

# 3. Install SMAC (for StarCraft II scenarios)
pip install git+https://github.com/oxwhirl/smac.git

# 4. Install StarCraft II (see detailed instructions below)

# 5. Run training
python train.py --env_name StarCraft2 --scenario_name 3m
```

## Detailed Installation

### 1. Python Environment

We recommend using Python 3.8+ and a virtual environment:

```bash
# Create virtual environment
conda create -n hierarchical_comm python=3.8
conda activate hierarchical_comm

# Or use venv
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# venv\Scripts\activate  # Windows

# Install dependencies
pip install torch>=1.9.0 numpy gym
```

### 2. SMAC (StarCraft Multi-Agent Challenge)

SMAC is based on StarCraft II and provides various multi-agent combat scenarios.

#### Option A: Linux (Recommended for servers)

```bash
# Download StarCraft II Linux version (4.10)
mkdir -p ~/StarCraftII
wget https://blzdistsc2-a.akamaihd.net/Linux/SC2.4.10.zip -O ~/SC2.zip
unzip ~/SC2.zip -d ~/

# Set environment variable
export SC2PATH=~/StarCraftII

# Install SMAC
pip install git+https://github.com/oxwhirl/smac.git

# Download SMAC maps
python -m smac.bin.map_list  # Check available maps
```

#### Option B: macOS

1. Download StarCraft II from Blizzard's website
2. Install normally
3. The path is usually: `/Applications/StarCraft II/`

```bash
export SC2PATH="/Applications/StarCraft II"
pip install git+https://github.com/oxwhirl/smac.git
```

#### Option C: Windows

1. Download and install StarCraft II from Battle.net
2. Default path: `C:\Program Files (x86)\StarCraft II\`
3. Set environment variable:

```powershell
$env:SC2PATH="C:\Program Files (x86)\StarCraft II"
pip install git+https://github.com/oxwhirl/smac.git
```

### 3. Verify Installation

```bash
python -c "
from smac.env import StarCraft2Env
env = StarCraft2Env(map_name='3m')
print('SMAC installed successfully!')
print(f'Map: {env.map_name}')
print(f'Agents: {env.n_agents}')
print(f'Episode limit: {env.episode_limit}')
env.close()
"
```

### 4. Optional: Install WandB for Logging

```bash
pip install wandb
wandb login  # Enter your API key
```

### 5. Optional: Install Matplotlib for Analysis

```bash
pip install matplotlib seaborn scipy  # For communication analysis scripts
```

## Environment Scenarios

### StarCraft II Maps

The SMAC benchmark provides various cooperative combat scenarios:

| Map | Agents | Difficulty | Description |
|-----|--------|------------|-------------|
| 3m | 3 | Easy | 3 Marines vs 3 Marines |
| 8m | 8 | Easy | 8 Marines vs 8 Marines |
| 25m | 25 | Hard | 25 Marines vs 25 Marines |
| 3s5z | 8 | Hard | 3 Stalkers + 5 Zealots vs same |
| 27m_vs_30m | 27 | Hard+ | 27 Marines vs 30 Marines |
| MMM2 | 10 | Hard+ | Mixed units battle |
| 3s5z_vs_3s6z | 9 | Hard+ | Asymmetric battle |

### Testing Without SMAC

If you cannot install SMAC, the code includes a `DummyEnv` for testing:

```bash
python train.py --env_name Dummy --num_agents 8
```

Note: This won't provide meaningful results but can verify the code runs.

## Troubleshooting

### Issue: "SC2PATH not found"

**Solution**: Set the environment variable:
```bash
export SC2PATH=/path/to/StarCraftII  # Linux/Mac
# or
$env:SC2PATH="C:\Program Files (x86)\StarCraft II"  # Windows PowerShell
```

Add to your `~/.bashrc` or `~/.zshrc` for persistence.

### Issue: "Map not found"

**Solution**: Download the SMAC map pack:
```bash
# Linux/Mac
wget https://github.com/oxwhirl/smac/releases/download/v1.0/SC2MapPack.zip -O ~/SC2MapPack.zip
unzip ~/SC2MapPack.zip -d ~/StarCraftII/Maps/

# Or use Python
python -c "from smac.env import StarCraft2Env; StarCraft2Env(map_name='3m')"
```

### Issue: CUDA out of memory

**Solutions**:
1. Reduce batch size or hidden dimensions:
```bash
python train.py --hidden_size 32 --strong_dim 32 --weak_dim 16
```

2. Use fewer rollout threads:
```bash
python train.py --n_rollout_threads 4
```

3. Reduce episode length:
```bash
python train.py --episode_length 100
```

4. Use CPU:
```bash
python train.py --cuda False
```

### Issue: Import errors

**Solution**: Ensure you're in the correct directory:
```bash
cd hierarchical_comm
python train.py ...
```

Make sure all `__init__.py` files are present in subdirectories.

### Issue: Slow training

**Solutions**:
1. Check GPU usage: `nvidia-smi`
2. Reduce number of agents or episode length
3. Use fewer PPO epochs:
```bash
python train.py --ppo_epoch 5
```

## Docker Setup (Optional)

For a reproducible environment, use Docker:

```dockerfile
FROM pytorch/pytorch:1.12.0-cuda11.3-cudnn8-runtime

WORKDIR /workspace
COPY requirements.txt .
RUN pip install -r requirements.txt
RUN pip install git+https://github.com/oxwhirl/smac.git

# Copy StarCraft II (mount as volume in production)
# COPY StarCraftII /StarCraftII
ENV SC2PATH=/StarCraftII

COPY . .
CMD ["python", "train.py"]
```

Build and run:
```bash
docker build -t hierarchical_comm .
docker run --gpus all -e SC2PATH=/StarCraftII -v /path/to/StarCraftII:/StarCraftII hierarchical_comm
```

## Next Steps

After installation:

1. **Quick test**: Run 3m scenario for 100k steps
   ```bash
   python train.py --scenario_name 3m --num_env_steps 100000
   ```

2. **Monitor training**: Use wandb or check console output

3. **Analyze results**: After training, analyze learned communication
   ```bash
   python scripts/analyze_communication.py --model_path results/model_1000.pt
   ```

## Getting Help

If you encounter issues:

1. Check [SMAC GitHub](https://github.com/oxwhirl/smac) for environment issues
2. Check [PyTorch forums](https://discuss.pytorch.org/) for training issues
3. Open an issue in this repository for algorithm-specific questions
