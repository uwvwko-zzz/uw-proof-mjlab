import torch
from torch import nn
from rsl_rl.models import MLPModel


class Teacher(MLPModel):
    def __init__(self, obs, *args, **kwargs):
        self.current_dim = obs["current"].shape[-1]
        super().__init__(obs, *args, **kwargs)
        self.prop = nn.Sequential(
            nn.Linear(obs["actor"].shape[-1], 128), nn.ELU(), nn.Linear(128, 32)
        )
        self.height = nn.Sequential(
            nn.Linear(obs["height"].shape[-1], 128),
            nn.ELU(),
            nn.Linear(128, 32),
            nn.Tanh(),
        )

    def _get_latent_dim(self):
        return 64 + self.current_dim

    def features(self, obs):
        x = super().get_latent(obs)
        history, current, scan = x.split(
            [obs[k].shape[-1] for k in self.obs_groups], -1
        )
        return self.prop(history), current, self.height(scan)

    def get_latent(self, obs, *args, **kwargs):
        p, c, h = self.features(obs)
        return torch.cat((p, c, h * obs["mask"]), -1)
