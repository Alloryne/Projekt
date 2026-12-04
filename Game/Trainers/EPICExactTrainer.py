from typing import Callable, Optional

import torch
import torch.nn as nn

from Game.Trainers.Trainer import ReportStrategy
from Game.Trainers.ExactBinaryTrainer import ExactBinaryTrainer


class EPICExactTrainer(ExactBinaryTrainer):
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
        total = 1 << n
        total_vs = 1 << (2 * n)

        device = self.device

        fp = self.for_player_report_accuracy
        ip = self.independent_report_accuracy
        np_ = self.next_player_report_accuracy

        player_ids = torch.arange(n, device=device)
        bit_positions = torch.arange(n, device=device)
        bit_masks = 1 << player_ids

        indices = torch.arange(total, device=device, dtype=torch.long)

        bits = (
                (indices[:, None] >> bit_positions) & 1
        ).float()

        vs_indices = torch.arange(
            total_vs, device=device, dtype=torch.long
        )

        vs_bits = (
                (vs_indices[:, None] >>
                 torch.arange(2 * n, device=device)) & 1
        ).float()

        v_bits = vs_bits[:, :n]
        s_bits = vs_bits[:, n:]

        # P(V, S).
        weights_vs = (1.0 / total) * torch.where(
            s_bits == v_bits,
            fp,
            1 - fp
        ).prod(dim=-1)

        # P(R | V).
        prob_r_given_v = torch.where(
            bits[None, :, :] == v_bits[:, None, :],
            ip,
            1 - ip
        ).prod(dim=-1)

        # P(N | V).
        prob_n_given_v = torch.where(
            bits[None, :, :] == v_bits[:, None, :],
            np_,
            1 - np_
        ).prod(dim=-1)

        # Referee report indices.
        r_shifted = indices[None, None, :] << n

        # Alternative self-reports.
        self_report_code = vs_indices >> n

        self_report_0 = (
                self_report_code[:, None] & ~bit_masks[None, :]
        )
        self_report_1 = (
                self_report_code[:, None] | bit_masks[None, :]
        )

        # Alternative peer reports.
        peer_report_0 = (
                indices[:, None] & ~bit_masks[None, :]
        )
        peer_report_1 = (
                indices[:, None] | bit_masks[None, :]
        )

        self._regret_cache = {
            "player_ids": player_ids,
            "bits": bits,
            "s_bits": s_bits,
            "weights_vs": weights_vs,
            "prob_r_given_v": prob_r_given_v,
            "prob_n_given_v": prob_n_given_v,
            "r_shifted": r_shifted,
            "self_report_0": self_report_0,
            "self_report_1": self_report_1,
            "peer_report_0": peer_report_0,
            "peer_report_1": peer_report_1,
        }

    def _get_regrets(self):
        """Calculates exact non-contingent regrets."""


        cache = self._regret_cache

        results = self.results

        player_ids = cache["player_ids"]
        bits = cache["bits"]

        weights_vs = cache["weights_vs"]
        prob_r_given_v = cache["prob_r_given_v"]
        prob_n_given_v = cache["prob_n_given_v"]

        r_shifted = cache["r_shifted"]

        if self.report_strategy is ReportStrategy.SELF_REPORT:

            indices_0 = (
                    cache["self_report_0"][:, :, None] |
                    r_shifted
            )

            indices_1 = (
                    cache["self_report_1"][:, :, None] |
                    r_shifted
            )

            utility_0 = (
                    results[indices_0, player_ids[None, :, None]]
                    * prob_r_given_v[:, None, :]
            ).sum(dim=-1)

            utility_1 = (
                    results[indices_1, player_ids[None, :, None]]
                    * prob_r_given_v[:, None, :]
            ).sum(dim=-1)

            truthful_utility = torch.where(
                cache["s_bits"] == 0,
                utility_0,
                utility_1
            )

            conditional_regret = (
                    torch.maximum(utility_0, utility_1)
                    - truthful_utility
            )

            regrets = (
                    conditional_regret * weights_vs[:, None]
            ).sum(dim=0)
        else:
            indices_0 = (
                    cache["peer_report_0"][:, :, None] |
                    r_shifted
            )

            indices_1 = (
                    cache["peer_report_1"][:, :, None] |
                    r_shifted
            )

            utility_0 = results[
                indices_0,
                player_ids[None, :, None]
            ]

            utility_1 = results[
                indices_1,
                player_ids[None, :, None]
            ]

            utility_0 = torch.einsum(
                "vr,nir->vni",
                prob_r_given_v,
                utility_0
            )

            utility_1 = torch.einsum(
                "vr,nir->vni",
                prob_r_given_v,
                utility_1
            )

            truthful_utility = torch.where(
                bits[None, :, :] == 0,
                utility_0,
                utility_1
            )

            conditional_regret = (
                    torch.maximum(utility_0, utility_1)
                    - truthful_utility
            )

            weights_outer = (
                    weights_vs[:, None] * prob_n_given_v
            )

            regrets = (
                    conditional_regret *
                    weights_outer[:, :, None]
            ).sum(dim=(0, 1))

        return regrets
