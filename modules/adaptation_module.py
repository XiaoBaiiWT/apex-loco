import torch
import torch.nn as nn

class AdaptationModule(nn.Module):
    def __init__(self, obs_dim=42, history_len=50, latent_dim=8):
        super().__init__()
        self.obs_dim = obs_dim
        self.history_len = history_len
        self.latent_dim = latent_dim
        self.temporal_cnn = nn.Sequential(
            nn.Conv1d(obs_dim, 32, kernel_size=3, stride=1),
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=3, stride=1),
            nn.ELU(),
            nn.Conv1d(32, 32, kernel_size=3, stride=1),
            nn.ELU()
        )
        cnn_out_len = history_len - 3*(3-1)  # 44
        self.fc = nn.Sequential(
            nn.Linear(32 * cnn_out_len, 128),
            nn.ELU(),
            nn.Linear(128, latent_dim)
        )

    def forward(self, obs_history):
        # obs_history: [batch, history_len, obs_dim]
        x = obs_history.permute(0, 2, 1)  # [batch, obs_dim, history_len]
        x = self.temporal_cnn(x)
        x = x.flatten(1)
        return self.fc(x)
