from typing import Callable, Optional

import torch
import torch.nn as nn

from Game.Trainers.Trainer import ReportStrategy
from Game.Trainers.ExactBinaryTrainer import ExactBinaryTrainer


class BICExactTrainer(ExactBinaryTrainer):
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

    def _set_constants(self):
        """Precomputes tensors independent of model parameters."""
        super()._set_constants()

        n = self.players_num
        input_size = 2 * n
        total = 1 << input_size

        # Generate all binary vectors
        indices = torch.arange(total, device=self.device, dtype=torch.long)

        # Find indices of alternate vectors (flip each of the first n bits)
        player_ids = torch.arange(n, device=self.device)

        bit_positions = torch.arange(input_size, device=self.device)
        x = ((indices[:, None] >> bit_positions) & 1).float()

        ip = self.independent_report_accuracy
        fp = self.for_player_report_accuracy
        np = self.next_player_report_accuracy

        p_self = self.self_probability
        a_self = p_self / (1 - p_self)
        b_self = (1 - p_self) / p_self

        p_other = self.other_probability
        a_other = p_other / (1 - p_other)
        b_other = (1 - p_other) / p_other

        # Reports from players
        from_player_bits = x[:, :n]
        # Reports from independent
        independent_bits = x[:, n:]

        independent_shifted = independent_bits.roll(shifts=-1, dims=-1)
        player_shifted = from_player_bits.roll(shifts=1, dims=-1)

        def calculate_weights(report):
            # For every player i and every possible vector submitted to the mechanism
            # we calculate a ratio of vector's likelihoods --
            # when all players report genuienly as the denominator
            # and when the player i actually got signal 'report'
            # but might have reported something else.
            return torch.where(
                (from_player_bits == 1 - report) & (independent_bits == report),
                a_self,
                torch.where(
                    (from_player_bits == 1 - report) & (independent_bits == 1 - report),
                    b_self,
                    1.0
                )
            )

        def calculate_weights_other(other_report):
            # For every player i and every possible vector submitted to the mechanism
            # we calculate a ratio of vector's likelihoods --
            # when all players report genuienly as the denominator
            # and when the player i actually got signal 'report'
            # but might have reported something else.
            weights_other = torch.where(
                (from_player_bits == 1 - other_report) &
                (independent_shifted == other_report),
                a_other,
                torch.where(
                    (from_player_bits == 1 - other_report) &
                    (independent_shifted == 1 - other_report),
                    b_other,
                    1.0
                )
            )
            return weights_other

        def calculate_weights_self(self_report):
            a = (player_shifted == self_report)
            b = (independent_bits == self_report)
            denominator = torch.where(a ^ b, 1 - p_other, p_other)

            a = a.to(torch.float32)
            b = b.to(torch.float32)
            numerator = (
                                fp * (np * a + (1 - np) * (1 - a)) * (ip * b + (1 - ip) * (1 - b))
                                +
                                (1 - fp) * (np * (1 - a) + (1 - np) * a) * (ip * (1 - b) + (1 - ip) * b)
                        ) * 2
            weights = numerator / denominator
            return weights


        self._regret_cache = {
            "player_ids": player_ids,
            "self_report_weights": [calculate_weights(0), calculate_weights(1)],
            "other_report_weights_self": [calculate_weights_self(0), calculate_weights_self(1)],
            "other_report_weights_other": [calculate_weights_other(0), calculate_weights_other(1)],
        }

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

        bit_positions = torch.arange(input_size, device=self.device)
        x = ((indices[:, None] >> bit_positions) & 1).float()

        regrets = torch.zeros(n, device=self.device)

        # Reports from players
        from_player_bits = x[:, :n]

        mask_1 = from_player_bits == 1
        mask_0 = ~mask_1

        def calculate_regret(_adjusted_results, _self_report):
            sum_1 = (_adjusted_results * mask_1).sum(dim=0)
            sum_0 = (_adjusted_results * mask_0).sum(dim=0)

            if _self_report == 0:
                return torch.relu(sum_1 - sum_0)
            return torch.relu(sum_0 - sum_1)

        if self.report_strategy is ReportStrategy.SELF_REPORT:
            for self_report in (0, 1):
                regrets += calculate_regret(
                    results * self._regret_cache['self_report_weights'][self_report] * self.prod_weights,
                    self_report
                )
            regrets /= 2
        else:
            for self_report in (0, 1):
                for other_report in (0, 1):
                    # The player got signal on themselves self_report and on the other player other report

                    # How results are weighted to calculate regrets
                    # self.prod_weights is the probability of a vector that elicited the result
                    # being submitted assuming all the players are truthful

                    # We add weights that are the ratio between probabilites of the vector being submitted
                    # with the denominator being the probability in case all the agents are truthful
                    # and the numerator probability in case that the ith agent got a signal on the i+1 th agent
                    # equal to other_report and might be lying
                    weights_other = self._regret_cache["other_report_weights_other"][other_report]
                    # We add weights that are the ratio between probabilites of the reports about the ith player
                    # being submitted
                    # the denominator being where there the ith player has no knowledge og his own suitability
                    # and the numerator being where he has a signal self_report
                    weights = self._regret_cache["other_report_weights_self"][self_report]
                    adjusted_results = (
                            results * self.prod_weights * weights_other * weights
                    )
                    _regrets = calculate_regret(adjusted_results, other_report)
                    regrets += _regrets

            regrets /= 4

        return regrets


