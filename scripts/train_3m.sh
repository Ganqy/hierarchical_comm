#!/bin/bash
# Train on 3m scenario (3 Marines)

python train.py \
    --env_name StarCraft2 \
    --scenario_name 3m \
    --num_agents 3 \
    --episode_length 200 \
    --n_rollout_threads 8 \
    --num_env_steps 1000000 \
    --seed 1 \
    --hidden_size 64 \
    --strong_sparsity 0.3 \
    --weak_sparsity 0.1 \
    --strong_dim 64 \
    --weak_dim 32 \
    --comm_heads 4 \
    --gumbel_tau 0.1 \
    --comm_reg_coef 0.01 \
    --lr 5e-4 \
    --critic_lr 5e-4 \
    --ppo_epoch 15 \
    --num_mini_batch 1 \
    --entropy_coef 0.01 \
    --value_loss_coef 1.0 \
    --experiment_name "hierarchical_3m" \
    --save_interval 100 \
    --log_interval 10 \
    --use_eval \
    --eval_interval 50 \
    --eval_episodes 32
