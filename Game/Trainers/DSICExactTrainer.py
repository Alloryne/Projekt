from typing import Callable, Optional

import torch
import torch.nn as nn

from Game.Trainers.Trainer import ReportStrategy
from Game.Trainers.ExactBinaryTrainer import ExactBinaryTrainer


class DSICExactTrainer(ExactBinaryTrainer):
    """
    Trainer for training a planner objective-maximising mechanism
    for selecting a winner.

    Arguments
    - model: nn.Module holding parameters w
    - objective_fn: callable(model, eps_reports, true_reports) -> utility of planner for given reports
    - utility_fn: callable(model, eps_reports, true_reports, i) -> utility tensor for a single player i
    - num_players: number of players n,
    - rho_scheduler: callable(t) -> rho,
    - device: torch device
    """

    def __init__(
            self,
            **kwargs,
    ):
        super().__init__(**kwargs)

    def _get_regrets(self):
        """
        Calculates exact regrets assuming agents have binary valuations.
        :return:
        """

        # 1. Get model results for all the combinations
        # 2. For every player index i
        # 3. Check the difference between combination where combination has 0 at spot vs 1 at spot
        # 4. Check if the independent report is the same, different to calculate weight

        # 1. Tensor (2n, 2 ** 2n) with every combination (maybe don't actually put into memory?)
        # 2. Calculate results of the model on the combinations
        n = self.players_num
        input_size = 2 * n
        total = 1 << input_size

        # Generate all binary vectors
        indices = torch.arange(total, device=self.device, dtype=torch.long)

        results = self.results

        # Find indices of alternate vectors (flip each of the first n bits)
        player_ids = torch.arange(n, device=self.device)
        alternate_indices = indices[:, None] ^ (1 << player_ids[None, :])

        # Get corresponding alternate outputs
        alternate_results = results[alternate_indices, player_ids[None, :]]

        # Apply regret adjustment
        adjusted_results = torch.relu(
            alternate_results - results
        )

        # Apply weights
        adjusted_results = adjusted_results * self.prod_weights


        # Sum regrets
        regrets = adjusted_results.sum(dim=0)

        return regrets
