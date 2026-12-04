import torch
import torch.nn as nn


class BaseModel(nn.Module):
    """
    A general model that represents a parametrised mechanism for allocating the reward to player.
    It takes input as a vector that has first values reported from the players and then values from independent report.
    Returns probabilites of choosing a given player.
    """
    def __init__(self, players_num, hidden_layers=1, hidden_dim=None):
        super().__init__()
        self.n_players = players_num
        if hidden_dim is None:
            hidden_dim = players_num

        layers = []
        input_dim = players_num * 2

        layers.append(nn.Linear(input_dim, hidden_dim))
        layers.append(nn.Tanh())

        for _ in range(hidden_layers - 1):
            layers.append(nn.Linear(hidden_dim, hidden_dim))
            layers.append(nn.Tanh())

        layers.append(nn.Linear(hidden_dim, players_num))

        self.net = nn.Sequential(*layers)

    def forward(self, reports):
        x = self.net(reports)
        return torch.softmax(x, dim=1)
