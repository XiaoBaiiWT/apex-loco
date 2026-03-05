import torch
import torch.nn as nn
from torch.distributions import Normal

class ActorCritic(nn.Module):
    is_recurrent = False
    def __init__(self, num_actor_obs, num_critic_obs, num_actions,
                 actor_hidden_dims=[512,256,128],
                 critic_hidden_dims=[512,256,128],
                 activation="elu", init_noise_std=1.0,
                 num_env_params=1, latent_dim=8, **kwargs):
        if kwargs:
            print("ActorCritic got unexpected kwargs: " + str(list(kwargs.keys())))
        super().__init__()
        self.num_actor_obs = num_actor_obs
        self.latent_dim = latent_dim
        self.env_encoder = nn.Sequential(
            nn.Linear(num_env_params, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, latent_dim))
        def build_mlp(in_dim, out_dim, hidden):
            layers = [nn.Linear(in_dim, hidden[0]), nn.ELU()]
            for i in range(len(hidden)):
                next_dim = hidden[i+1] if i+1 < len(hidden) else out_dim
                layers += [nn.Linear(hidden[i], next_dim)]
                if i+1 < len(hidden): layers += [nn.ELU()]
            return nn.Sequential(*layers)
        self.actor = build_mlp(num_actor_obs + latent_dim, num_actions, actor_hidden_dims)
        self.critic = build_mlp(num_critic_obs, 1, critic_hidden_dims)
        self.std = nn.Parameter(init_noise_std * torch.ones(num_actions))
        self.distribution = None
        torch.distributions.Normal.set_default_validate_args = False

    def reset(self, dones=None): pass
    def forward(self): raise NotImplementedError

    @property
    def action_mean(self): return self.distribution.mean
    @property
    def action_std(self): return self.distribution.stddev
    @property
    def entropy(self): return self.distribution.entropy().sum(dim=-1)

    def encode(self, observations):
        props = observations[:, :self.num_actor_obs]
        env_params = observations[:, self.num_actor_obs:]
        z = self.env_encoder(env_params)
        return torch.cat((props, z), dim=-1)

    def update_distribution(self, observations):
        mean = self.actor(self.encode(observations))
        self.distribution = Normal(mean, mean*0. + self.std)

    def act(self, observations, **kwargs):
        self.update_distribution(observations)
        return self.distribution.sample()

    def get_actions_log_prob(self, actions):
        return self.distribution.log_prob(actions).sum(dim=-1)

    def act_inference(self, observations):
        return self.actor(self.encode(observations))

    def evaluate(self, critic_observations, **kwargs):
        return self.critic(critic_observations)

def get_activation(act_name):
    return {"elu": nn.ELU(), "relu": nn.ReLU(), "selu": nn.SELU(),
            "lrelu": nn.LeakyReLU(), "tanh": nn.Tanh()}.get(act_name, nn.ELU())
