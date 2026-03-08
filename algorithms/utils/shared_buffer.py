"""
Shared Replay Buffer for multi-agent training.
Supports recurrent policies and proper handling of episode boundaries.
"""

import torch
import numpy as np


class SharedReplayBuffer:
    """
    Replay buffer for collecting trajectories from multiple agents.
    
    Supports:
    - Recurrent policies (RNN hidden states)
    - Value normalization
    - GAE (Generalized Advantage Estimation)
    """
    
    def __init__(self, args, num_agents, obs_space, cent_obs_space, act_space):
        self.args = args
        self.num_agents = num_agents
        self.episode_length = args.episode_length
        self.n_rollout_threads = args.n_rollout_threads
        self.hidden_size = args.hidden_size
        self.recurrent_N = args.recurrent_N
        self.gamma = args.gamma
        self.gae_lambda = args.gae_lambda
        self._use_gae = args.use_gae
        self._use_popart = getattr(args, 'use_popart', False)
        self._use_valuenorm = getattr(args, 'use_valuenorm', True)
        
        # Observation shapes
        obs_shape = self._get_shape_from_obs_space(obs_space)
        cent_obs_shape = self._get_shape_from_obs_space(cent_obs_space)
        
        # Allocate buffers
        self.obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, *obs_shape), dtype=np.float32)
        self.cent_obs = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, *cent_obs_shape), dtype=np.float32)
        
        # Actions
        act_shape = self._get_shape_from_act_space(act_space)
        self.actions = np.zeros((self.episode_length, self.n_rollout_threads, num_agents, act_shape), dtype=np.float32)
        
        # Action log probs
        self.action_log_probs = np.zeros((self.episode_length, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        
        # Rewards and values
        self.rewards = np.zeros((self.episode_length, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        self.value_preds = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        self.returns = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        
        # Masks and active masks
        self.masks = np.ones((self.episode_length + 1, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        self.active_masks = np.ones((self.episode_length + 1, self.n_rollout_threads, num_agents, 1), dtype=np.float32)
        
        # RNN states
        self.rnn_states = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        self.rnn_states_critic = np.zeros((self.episode_length + 1, self.n_rollout_threads, num_agents, self.recurrent_N, self.hidden_size), dtype=np.float32)
        
        # Available actions (for discrete action spaces with constraints)
        if act_space.__class__.__name__ == 'Discrete':
            self.available_actions = np.ones((self.episode_length + 1, self.n_rollout_threads, num_agents, act_space.n), dtype=np.float32)
        else:
            self.available_actions = None
        
        self.step = 0
    
    def _get_shape_from_obs_space(self, obs_space):
        """Get shape from observation space."""
        if obs_space.__class__.__name__ == 'Box':
            return obs_space.shape
        elif obs_space.__class__.__name__ == 'list':
            return obs_space
        else:
            raise NotImplementedError
    
    def _get_shape_from_act_space(self, act_space):
        """Get shape from action space."""
        if act_space.__class__.__name__ == 'Discrete':
            return 1
        elif act_space.__class__.__name__ == 'Box':
            return act_space.shape[0]
        elif act_space.__class__.__name__ == 'MultiDiscrete':
            return len(act_space.high)
        else:
            raise NotImplementedError
    
    def insert(self, obs, cent_obs, rnn_states, rnn_states_critic, actions, action_log_probs,
               value_preds, rewards, masks, active_masks=None, available_actions=None):
        """Insert new data into buffer."""
        self.obs[self.step + 1] = obs.copy()
        self.cent_obs[self.step + 1] = cent_obs.copy()
        self.rnn_states[self.step + 1] = rnn_states.copy()
        self.rnn_states_critic[self.step + 1] = rnn_states_critic.copy()
        self.actions[self.step] = actions.copy()
        self.action_log_probs[self.step] = action_log_probs.copy()
        self.value_preds[self.step] = value_preds.copy()
        self.rewards[self.step] = rewards.copy()
        self.masks[self.step + 1] = masks.copy()
        
        if active_masks is not None:
            self.active_masks[self.step + 1] = active_masks.copy()
        
        if available_actions is not None:
            self.available_actions[self.step + 1] = available_actions.copy()
        
        self.step = (self.step + 1) % self.episode_length
    
    def after_update(self):
        """Copy last step to first position after update."""
        self.obs[0] = self.obs[-1].copy()
        self.cent_obs[0] = self.cent_obs[-1].copy()
        self.rnn_states[0] = self.rnn_states[-1].copy()
        self.rnn_states_critic[0] = self.rnn_states_critic[-1].copy()
        self.masks[0] = self.masks[-1].copy()
        self.active_masks[0] = self.active_masks[-1].copy()
        
        if self.available_actions is not None:
            self.available_actions[0] = self.available_actions[-1].copy()
    
    def compute_returns(self, next_value, value_normalizer=None):
        """
        Compute returns using GAE or discounted returns.
        
        Args:
            next_value: Value prediction for next state
            value_normalizer: Value normalizer (PopArt or ValueNorm)
        """
        self.value_preds[-1] = next_value
        
        if self._use_gae:
            # GAE computation
            gae = 0
            for step in reversed(range(self.episode_length)):
                if self._use_popart or self._use_valuenorm:
                    # Normalize values
                    delta = (self.rewards[step] +
                             self.gamma * value_normalizer.denormalize(self.value_preds[step + 1]) *
                             self.masks[step + 1] -
                             value_normalizer.denormalize(self.value_preds[step]))
                    gae = delta + self.gamma * self.gae_lambda * self.masks[step + 1] * gae
                    self.returns[step] = gae + value_normalizer.denormalize(self.value_preds[step])
                else:
                    delta = (self.rewards[step] +
                             self.gamma * self.value_preds[step + 1] * self.masks[step + 1] -
                             self.value_preds[step])
                    gae = delta + self.gamma * self.gae_lambda * self.masks[step + 1] * gae
                    self.returns[step] = gae + self.value_preds[step]
        else:
            # Discounted returns
            for step in reversed(range(self.episode_length)):
                self.returns[step] = (self.returns[step + 1] * self.gamma * self.masks[step + 1] +
                                     self.rewards[step])
    
    def feed_forward_generator(self, advantages, num_mini_batch):
        """Generate mini-batches for feed-forward policies."""
        episode_length, n_rollout_threads, num_agents = self.rewards.shape[:3]
        batch_size = n_rollout_threads * episode_length * num_agents
        assert batch_size >= num_mini_batch, f"Batch size {batch_size} < num_mini_batch {num_mini_batch}"
        
        mini_batch_size = batch_size // num_mini_batch
        sampler = np.random.permutation(batch_size)
        
        for i in range(num_mini_batch):
            ind = sampler[i * mini_batch_size:(i + 1) * mini_batch_size]
            
            # Reshape and index
            obs = self.obs[:-1].reshape(-1, *self.obs.shape[3:])[ind]
            cent_obs = self.cent_obs[:-1].reshape(-1, *self.cent_obs.shape[3:])[ind]
            actions = self.actions.reshape(-1, *self.actions.shape[3:])[ind]
            value_preds = self.value_preds[:-1].reshape(-1, *self.value_preds.shape[3:])[ind]
            returns = self.returns[:-1].reshape(-1, *self.returns.shape[3:])[ind]
            masks = self.masks[:-1].reshape(-1, *self.masks.shape[3:])[ind]
            active_masks = self.active_masks[:-1].reshape(-1, *self.active_masks.shape[3:])[ind]
            action_log_probs = self.action_log_probs.reshape(-1, *self.action_log_probs.shape[3:])[ind]
            adv_targ = advantages.reshape(-1, *advantages.shape[3:])[ind]
            
            if self.available_actions is not None:
                available_actions = self.available_actions[:-1].reshape(-1, *self.available_actions.shape[3:])[ind]
            else:
                available_actions = None
            
            yield (torch.from_numpy(cent_obs), torch.from_numpy(obs),
                   torch.zeros((len(ind), self.recurrent_N, self.hidden_size)),  # Dummy RNN states
                   torch.zeros((len(ind), self.recurrent_N, self.hidden_size)),
                   torch.from_numpy(actions), torch.from_numpy(value_preds),
                   torch.from_numpy(returns), torch.from_numpy(masks),
                   torch.from_numpy(active_masks), torch.from_numpy(action_log_probs),
                   torch.from_numpy(adv_targ),
                   torch.from_numpy(available_actions) if available_actions is not None else None)
    
    def recurrent_generator(self, advantages, num_mini_batch, data_chunk_length):
        """Generate mini-batches for recurrent policies."""
        episode_length, n_rollout_threads, num_agents = self.rewards.shape[:3]
        
        # Compute padding and num chunks
        padded_episode_length = ((episode_length // data_chunk_length) + 1) * data_chunk_length
        padding_length = padded_episode_length - episode_length
        
        # Pad data
        obs = np.concatenate([self.obs, np.zeros((padding_length, n_rollout_threads, num_agents, *self.obs.shape[3:]))], axis=0)
        cent_obs = np.concatenate([self.cent_obs, np.zeros((padding_length, n_rollout_threads, num_agents, *self.cent_obs.shape[3:]))], axis=0)
        actions = np.concatenate([self.actions, np.zeros((padding_length, n_rollout_threads, num_agents, *self.actions.shape[3:]))], axis=0)
        rewards = np.concatenate([self.rewards, np.zeros((padding_length, n_rollout_threads, num_agents, 1))], axis=0)
        value_preds = np.concatenate([self.value_preds, np.zeros((padding_length, n_rollout_threads, num_agents, 1))], axis=0)
        returns = np.concatenate([self.returns, np.zeros((padding_length, n_rollout_threads, num_agents, 1))], axis=0)
        masks = np.concatenate([self.masks, np.ones((padding_length, n_rollout_threads, num_agents, 1))], axis=0)
        active_masks = np.concatenate([self.active_masks, np.ones((padding_length, n_rollout_threads, num_agents, 1))], axis=0)
        action_log_probs = np.concatenate([self.action_log_probs, np.zeros((padding_length, n_rollout_threads, num_agents, 1))], axis=0)
        advantages = np.concatenate([advantages, np.zeros((padding_length, n_rollout_threads, num_agents, 1))], axis=0)
        
        if self.available_actions is not None:
            available_actions = np.concatenate([self.available_actions, 
                                              np.ones((padding_length, n_rollout_threads, num_agents, *self.available_actions.shape[3:]))], axis=0)
        else:
            available_actions = None
        
        # Reshape into chunks
        n_chunks = padded_episode_length // data_chunk_length
        obs = obs.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, *obs.shape[3:])
        cent_obs = cent_obs.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, *cent_obs.shape[3:])
        actions = actions.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, *actions.shape[3:])
        rewards = rewards.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, 1)
        value_preds = value_preds.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, 1)
        returns = returns.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, 1)
        masks = masks.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, 1)
        active_masks = active_masks.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, 1)
        action_log_probs = action_log_probs.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, 1)
        advantages = advantages.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, 1)
        
        if available_actions is not None:
            available_actions = available_actions.reshape(n_chunks, data_chunk_length, n_rollout_threads, num_agents, *available_actions.shape[3:])
        
        # Sample chunks
        batch_size = n_chunks * n_rollout_threads * num_agents
        assert batch_size >= num_mini_batch
        
        mini_batch_size = batch_size // num_mini_batch
        rand = np.random.permutation(batch_size)
        
        for i in range(num_mini_batch):
            ind = rand[i * mini_batch_size:(i + 1) * mini_batch_size]
            
            # Convert to chunk indices
            chunk_idx = ind // (n_rollout_threads * num_agents)
            env_idx = (ind % (n_rollout_threads * num_agents)) // num_agents
            agent_idx = ind % num_agents
            
            # Gather data
            obs_batch = torch.from_numpy(obs[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, *obs.shape[4:])
            cent_obs_batch = torch.from_numpy(cent_obs[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, *cent_obs.shape[4:])
            actions_batch = torch.from_numpy(actions[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, *actions.shape[4:])
            value_preds_batch = torch.from_numpy(value_preds[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, 1)
            returns_batch = torch.from_numpy(returns[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, 1)
            masks_batch = torch.from_numpy(masks[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, 1)
            active_masks_batch = torch.from_numpy(active_masks[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, 1)
            old_action_log_probs_batch = torch.from_numpy(action_log_probs[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, 1)
            adv_targ = torch.from_numpy(advantages[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, 1)
            
            # RNN states - take first state of each chunk
            rnn_states_batch = torch.from_numpy(self.rnn_states[0, env_idx, agent_idx])
            rnn_states_critic_batch = torch.from_numpy(self.rnn_states_critic[0, env_idx, agent_idx])
            
            if available_actions is not None:
                available_actions_batch = torch.from_numpy(available_actions[chunk_idx, :, env_idx, agent_idx]).transpose(0, 1).reshape(-1, *available_actions.shape[4:])
            else:
                available_actions_batch = None
            
            yield (cent_obs_batch, obs_batch, rnn_states_batch, rnn_states_critic_batch,
                   actions_batch, value_preds_batch, returns_batch, masks_batch,
                   active_masks_batch, old_action_log_probs_batch, adv_targ, available_actions_batch)
