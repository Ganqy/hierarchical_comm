#!/bin/bash
# Train on large-scale scenario (27m_vs_30m)
# Tests scalability of hierarchical communication

python train.py \
    --env_name StarCraft2 \
    --scenario_name 27m_vs_30m \
    --num_agents 27 \
    --episode_length 200 \
    --n_rollout_threads 8 \
    --num_env_steps 10000000 \
    --seed 1 \
    --hidden_size 64 \
    --strong_sparsity 0.25 \
    --weak_sparsity 0.15 \
    --strong_dim 64 \
    --weak_dim 32 \
    --comm_heads 4 \
    --gumbel_tau 0.1 \
    --comm_reg_coef 0.005 \
    --lr 3e-4 \
    --critic_lr 3e-4 \
    --ppo_epoch 15 \
    --num_mini_batch 4 \
    --entropy_coef 0.01 \
    --value_loss_coef 1.0 \
    --experiment_name "hierarchical_27m_vs_30m" \
    --save_interval 200 \
    --log_interval 20 \
    --use_eval \
    --eval_interval 100 \
    --eval_episodes 32 \
    --use_wandb \
    --use_linear_lr_decay
