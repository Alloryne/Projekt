from typing import Callable

import torch
import torch.nn as nn


# Evaluation
class ArgmaxMechanism(nn.Module):
    """
    Mechanism that expects flattened input:
    shape (B, 2 * n_players)
    first n = by_player_reports
    next  n = independent_reports
    """

    def __init__(self, players_num: int = 2):
        super().__init__()
        self.players_num = players_num

    def forward(self, reports):
        """
        reports: (B, 2*n_players)
        """
        B = reports.size(0)
        n = self.players_num
        independent_reports = reports[:, n:]  # (B, n)

        winner = independent_reports.argmax(dim=1)  # (B,)
        one_hot = torch.zeros_like(independent_reports)
        one_hot[torch.arange(B), winner] = 1.0
        return one_hot


