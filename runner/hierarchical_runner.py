"""
Training runner for Hierarchical Communication algorithm.
"""

import time
import numpy as np
import torch
from collections import defaultdict


class HierarchicalRunner:
    """
    Runner for training hierarchical communication policies.
    
    Handles:
    - Environment interaction
    - Data collection
    - Training loop
    - Evaluation
    - Logging
    """
    
    def __init__(self, args, env, policy, buffer, trainer, device=torch.device("cpu")):
        self.args = args
        self.env = env
        self.policy = policy
        self.buffer = buffer
        self.trainer = trainer
        self.device = device
        
        # Training state
        self.episodes = 0
        self.total_steps = 0
        
        # Logging
        self.train_infos = defaultdict(list)
        
    def run(self):
        """Main training loop."""
        start_time = time.time()
        
        while self.total_steps < self.args.num_env_steps:
            # Collect trajectories
            self.collect_episodes()
            
            # Compute returns
            next_values = self.compute_next_values()
            self.buffer.compute_returns(next_values, self.policy.critic.v_out)
            
            # Train
            train_info = self.trainer.train(self.buffer, update_actor=True)
            
            # Update training stats
            self.episodes += 1
            self.total_steps += self.args.episode_length * self.args.n_rollout_threads
            
            # Log
            self.log_train(train_info, start_time)
            
            # Save
            if self.episodes % self.args.save_interval == 0:
                self.save_model()
            
            # Evaluate
            if self.args.use_eval and self.episodes % self.args.eval_interval == 0:
                eval_info = self.evaluate()
                self.log_eval(eval_info)
            
            # Prepare for next iteration
            self.buffer.after_update()
            
            # Learning rate decay
            if self.args.use_linear_lr_decay:
                self.policy.lr_decay(self.episodes, self.args.num_env_steps // 
                                    (self.args.episode_length * self.args.n_rollout_threads))
        
        # Final save
        self.save_model()
    
    def collect_episodes(self):
        """Collect episodes from environment."""
        self.policy.prep_rollout()
        
        for step in range(self.args.episode_length):
            # Get observations
            obs = self.env.get_obs()
            cent_obs = self.env.get_state()
            
            # Get actions
            values, actions, action_log_probs, rnn_states_actor, rnn_states_critic, comm_info = \
                self.policy.get_actions(
                    cent_obs, obs,
                    self.buffer.rnn_states[step],
                    self.buffer.rnn_states_critic[step],
                    self.buffer.masks[step]
                )
            
            # Environment step
            obs, rewards, dones, infos = self.env.step(actions)
            
            # Process dones and masks
            masks = np.ones((self.args.n_rollout_threads, self.args.num_agents, 1), dtype=np.float32)
            active_masks = np.ones((self.args.n_rollout_threads, self.args.num_agents, 1), dtype=np.float32)
            
            for i, done in enumerate(dones):
                if done:
                    masks[i] = 0.0
                    active_masks[i] = 0.0
            
            # Insert into buffer
            self.buffer.insert(
                obs=obs,
                cent_obs=cent_obs,
                rnn_states=rnn_states_actor,
                rnn_states_critic=rnn_states_critic,
                actions=actions,
                action_log_probs=action_log_probs,
                value_preds=values,
                rewards=rewards,
                masks=masks,
                active_masks=active_masks
            )
            
            # Log communication info if first step
            if step == 0 and 'strong_density' in comm_info:
                self.train_infos['strong_density'].append(comm_info['strong_density'])
                self.train_infos['weak_density'].append(comm_info['weak_density'])
    
    def compute_next_values(self):
        """Compute value predictions for next states."""
        self.policy.prep_rollout()
        
        next_cent_obs = self.env.get_state()
        next_values, _, _ = self.policy.critic(
            next_cent_obs,
            self.buffer.rnn_states_critic[-1],
            self.buffer.masks[-1],
            training=False
        )
        
        return next_values.detach().cpu().numpy()
    
    def evaluate(self):
        """Evaluate current policy."""
        self.policy.prep_rollout()
        
        eval_episodes = self.args.eval_episodes
        eval_rewards = []
        eval_win_rates = []
        
        for _ in range(eval_episodes):
            episode_reward = 0
            done = False
            step = 0
            
            # Reset environment
            obs = self.env.reset()
            rnn_states = np.zeros((self.args.n_rollout_threads, self.args.num_agents, 
                                  self.args.recurrent_N, self.args.hidden_size))
            masks = np.ones((self.args.n_rollout_threads, self.args.num_agents, 1))
            
            while not done and step < self.args.episode_length:
                cent_obs = self.env.get_state()
                
                # Get actions (deterministic)
                actions, rnn_states = self.policy.act(
                    obs, rnn_states, masks, deterministic=True
                )
                
                # Step
                obs, rewards, dones, infos = self.env.step(actions)
                episode_reward += rewards.mean()
                step += 1
                
                # Update masks
                for i, d in enumerate(dones):
                    if d:
                        masks[i] = 0.0
                        done = True
            
            eval_rewards.append(episode_reward)
            
            # Check for win if environment provides battle won info
            if hasattr(self.env, 'get_battles_won'):
                eval_win_rates.append(self.env.get_battles_won()[0])
        
        eval_info = {
            'eval_reward': np.mean(eval_rewards),
            'eval_reward_std': np.std(eval_rewards),
        }
        
        if eval_win_rates:
            eval_info['eval_win_rate'] = np.mean(eval_win_rates)
        
        return eval_info
    
    def log_train(self, train_info, start_time):
        """Log training information."""
        elapsed_time = time.time() - start_time
        fps = self.total_steps / elapsed_time
        
        log_str = f"Episode {self.episodes} | Steps {self.total_steps} | FPS {fps:.0f}\n"
        log_str += f"  Value Loss: {train_info['value_loss']:.4f}\n"
        log_str += f"  Policy Loss: {train_info['policy_loss']:.4f}\n"
        log_str += f"  Entropy: {train_info['dist_entropy']:.4f}\n"
        log_str += f"  Comm Loss: {train_info['comm_loss']:.4f}\n"
        log_str += f"  Strong Density: {train_info['strong_density']:.4f}\n"
        log_str += f"  Weak Density: {train_info['weak_density']:.4f}\n"
        
        print(log_str)
        
        # Log to wandb if enabled
        if self.args.use_wandb:
            import wandb
            wandb.log({
                'train/value_loss': train_info['value_loss'],
                'train/policy_loss': train_info['policy_loss'],
                'train/entropy': train_info['dist_entropy'],
                'train/comm_loss': train_info['comm_loss'],
                'comm/strong_density': train_info['strong_density'],
                'comm/weak_density': train_info['weak_density'],
                'train/episode': self.episodes,
                'train/total_steps': self.total_steps,
                'train/fps': fps
            })
    
    def log_eval(self, eval_info):
        """Log evaluation information."""
        log_str = f"  Eval Reward: {eval_info['eval_reward']:.2f} ± {eval_info['eval_reward_std']:.2f}\n"
        if 'eval_win_rate' in eval_info:
            log_str += f"  Eval Win Rate: {eval_info['eval_win_rate']:.2%}\n"
        
        print(log_str)
        
        if self.args.use_wandb:
            import wandb
            wandb.log({
                'eval/reward': eval_info['eval_reward'],
                'eval/reward_std': eval_info['eval_reward_std'],
                'eval/episode': self.episodes
            })
    
    def save_model(self):
        """Save model checkpoint."""
        save_dir = f"./results/{self.args.experiment_name}/models"
        self.policy.save(save_dir, self.episodes)
        print(f"Model saved to {save_dir}/model_{self.episodes}.pt")
