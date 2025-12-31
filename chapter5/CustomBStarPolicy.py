import gym
import torch as th
import torch.nn as nn
from stable_baselines3.common.policies import ActorCriticPolicy


class CustomBStarPolicy(ActorCriticPolicy):
    def __init__(self, observation_space: gym.spaces.Space, action_space: gym.spaces.Space, lr_schedule, net_arch=None, **kwargs):
        super().__init__(observation_space, action_space, lr_schedule, net_arch=net_arch, **kwargs)

        hidden_size = self.mlp_extractor.latent_dim_pi
        self.action_net_raw = nn.Linear(hidden_size, 3)  # Output: [bid, ask, omega_raw]

        # Initialize omega bias to 0 → sigmoid(0) = 0.5 → neutral start
        with th.no_grad():
            self.action_net_raw.bias[2].fill_(0.0)

        # Initialize log_std to small value (safe default)
        action_dim = self.action_space.shape[0]
        self.log_std = th.nn.Parameter(th.ones(action_dim) * -1.0)

    def forward(self, obs, deterministic: bool = False):
        features = self.extract_features(obs)
        latent_pi, latent_vf = self.mlp_extractor(features)

        # Clamp raw actions to prevent extreme outputs
        raw_action = self.action_net_raw(latent_pi)
        raw_action = th.clamp(raw_action, -10.0, 10.0)

        # Apply sigmoid to omega (last dim)
        bid_ask = raw_action[:, :2]
        omega = th.sigmoid(raw_action[:, 2:3])
        actions = th.cat([bid_ask, omega], dim=1)

        # Check for NaN
        if th.isnan(actions).any():
            raise ValueError("NaN detected in action output")

        # Create action distribution explicitly from processed actions
        distribution = self.action_dist.proba_distribution(mean_actions=actions, log_std=self.log_std)
        value = self.value_net(latent_vf)
        log_prob = distribution.log_prob(actions)

        return actions, value, log_prob

    def _predict(self, observation: th.Tensor, deterministic: bool = False) -> th.Tensor:
        features = self.extract_features(observation)
        latent_pi, _ = self.mlp_extractor(features)
        raw_action = self.action_net_raw(latent_pi)
        raw_action = th.clamp(raw_action, -10.0, 10.0)

        bid_ask = raw_action[:, :2]
        omega = th.sigmoid(raw_action[:, 2:3])
        actions = th.cat([bid_ask, omega], dim=1)

        return actions
