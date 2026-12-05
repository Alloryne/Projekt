from itertools import combinations
from typing import Callable, Optional
from abc import abstractmethod

import torch
import torch.nn as nn
from tqdm import tqdm

from Game.Trainers.Trainer import Trainer, ReportStrategy


class ExactBinaryTrainer(Trainer):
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
        self.next_player_report_accuracy = None
        self.for_player_report_accuracy = None
        self.independent_report_accuracy = None


    def _set_constants(self):
        ip = self.independent_report_accuracy
        fp = self.for_player_report_accuracy
        np = self.next_player_report_accuracy

        self.self_probability = ip * fp + (1 - ip) * (1 - fp)
        self.other_probability = ip * np + (1 - ip) * (1 - np)

        n = self.players_num
        input_size = 2 * n
        total = 1 << input_size

        with torch.no_grad():
            indices = torch.arange(total, device=self.device, dtype=torch.long)

            bit_positions = torch.arange(input_size, device=self.device)
            x = ((indices[:, None] >> bit_positions) & 1).float()

            weights_independent = torch.where(
                x[:, n:] == 1,
                ip,
                1 - ip
            )

            if self.report_strategy is ReportStrategy.SELF_REPORT:
                weights = torch.where(
                    x[:, :n] == x[:, n:],
                    self.self_probability,
                    1 - self.self_probability
                )
                weights_for_player = torch.where(
                    x[:, :n] == 1,
                    fp,
                    1 - fp
                )
            else:
                weights = torch.where(
                    x[:, :n].roll(1, dims=-1) == x[:, n:],
                    self.other_probability,
                    1 - self.other_probability
                )
                weights_for_player = torch.where(
                    x[:, :n].roll(1, dims=-1) == 1,
                    np,
                    1 - np
                )
            self.prod_weights = weights.prod(dim=1)[:, None]
            self.objective_weights = (weights_independent * weights_for_player / weights)

    def _set_results(self):
        input_size = 2 * self.players_num
        total = 1 << input_size

        indices = torch.arange(total, device=self.device, dtype=torch.long)

        bit_positions = torch.arange(input_size, device=self.device)
        x = ((indices[:, None] >> bit_positions) & 1).float()

        self.results = self.model(x)

    @abstractmethod
    def _get_regrets(self):
        return torch.zeros(self.players_num, device=self.device)

    def _get_objective(
            self,
    ) -> torch.Tensor:
        results = self.results.clone()
        results *= self.prod_weights
        results *= self.objective_weights
        objective = results.sum() / 2 ** self.players_num
        return objective

    def _train_one_epoch(self, epoch_num=0):
        """
        One epoch loop over minibatches S_t.
        dataloader batch
        {
            'true_values',
            'for_player_reports',
            'for_next_player_reports',
            'independent_reports'
        }
        """
        t = 0
        metrics_list = []
        rho_epoch = self.rho_scheduler(epoch_num)

        iterations = range(10)

        pbar = tqdm(iterations, desc=f"Epoch {epoch_num}", disable=True)

        for _ in pbar:
            self._set_results()

            regrets_per_player = self._get_regrets()

            # 14-15 Compute Lagrangian gradient and update w
            # Build Lagrangian scalar: -objective + sum_i lambda_i * pos(regret_i) + (rho/2) * pos(regret_i)^2
            objective = self._get_objective()
            pos_regrets = torch.clamp(regrets_per_player, min=0.0)
            linear_penalty = (
                    self.lambda_vec * pos_regrets
            ).sum()

            quadratic_penalty = 0.5 * rho_epoch * (
                    pos_regrets ** 2
            ).sum()

            objective_term = -objective

            lagrangian = (
                    objective_term
                    + linear_penalty
                    + quadratic_penalty
            )

            self.optimizer.zero_grad()
            lagrangian.backward()
            self.optimizer.step()

            # 16-20 Update Lagrange multipliers once in Q iterations
            if ((epoch_num + 1) % self.q_number) == 0:
                # compute tilde_rgti(w_{t+1}) — here we use pos_regrets evaluated at new w (approx),
                # for simplicity we reuse pos_regrets computed above which used current model parameters
                # For a closer match you'd recompute regrets after the w update.
                self.lambda_vec = torch.clamp(
                    self.lambda_vec + rho_epoch * pos_regrets.detach(),
                    min=0.0
                )

            pbar.set_postfix({
                'lagrangian': f'{lagrangian.item():.10f}',
                'obj': f'{objective.item():.10f}',
                'linear': f'{linear_penalty.item():.10f}',
                'quad': f'{quadratic_penalty.item():.10f}',
                'max_regret': f'{pos_regrets.max().item():.10f}',
                'lambda': f'{self.lambda_vec.max().item():2f}',
                'rho': f'{rho_epoch:.10f}'
            })

            # store metrics for return
            metrics_list.append({
                'lagrangian': f'{lagrangian.item():.10f}',
                'obj': f'{objective.item():.10f}',
                'linear': f'{linear_penalty.item():.10f}',
                'quad': f'{quadratic_penalty.item():.10f}',
                'max_regret': f'{pos_regrets.max().item():.10f}',
                'lambda': f'{self.lambda_vec.max().item():2f}',
                'rho': f'{rho_epoch:.10f}'
            })

            t += 1
        self.scheduler.step()

        return metrics_list

    ### DEBUGGING ###
    def evaluate(self, model):
        self.model = model
        self.model.eval()
        self._set_constants()
        with torch.no_grad():
            self._set_results()
            objective = self._get_objective()
            regrets = self._get_regrets()
            return objective, regrets

    def evaluate_print(self, model):
        self.model = model
        self.model.eval()
        self._set_constants()
        with torch.no_grad():
            self._set_results()
            objective = self._get_objective()
            regrets = self._get_regrets()
            print(objective, regrets)
            self._print_results()
            self._print_pair_results()


    def _print_results(self):
        input_size = 2 * self.players_num
        total = 1 << input_size

        indices = torch.arange(total, device=self.device, dtype=torch.long)
        bit_positions = torch.arange(input_size, device=self.device)
        x = ((indices[:, None] >> bit_positions) & 1).float()

        with torch.no_grad():
            results = self.model(x)


        print("\n========== MODEL RESULTS ==========")

        for i in range(total):
            vector = x[i].cpu().int().tolist()
            result = results[i].detach().cpu().tolist()

            print(f"x = {vector}  ->  y = [{', '.join(f'{x:.4f}' for x in result)}]")

        print("===================================\n")


    def _print_pair_results(self):

        input_size = 2 * self.players_num
        total = 1 << input_size

        indices = torch.arange(total, device=self.device, dtype=torch.long)
        bit_positions = torch.arange(input_size, device=self.device)

        x = ((indices[:, None] >> bit_positions) & 1).float()

        with torch.no_grad():
            results = self.model(x)

        print("\n========== PAIR RESULTS ==========")

        positions = [(0, 0), (0, 1), (1, 0), (1, 1)]

        for x_1 in range(2):
            for y_1 in range(2):

                printed_z = set()

                for (i_1, j_1) in positions:
                    for (i_2, j_2) in positions:
                        for (i_3, j_3) in positions:

                            if self.report_strategy == ReportStrategy.OTHER_REPORT:
                                vector = [i_1, i_2, x_1, y_1, j_1, j_2]
                            else:
                                vector = [x_1, i_1, i_2, i_3,
                                          y_1, j_1, j_2, j_3]

                            index = sum(
                                bit << k for k, bit in enumerate(vector)
                            )

                            z = [0, 0, 0, 0]
                            z[2 * i_1 + j_1] += 1
                            z[2 * i_2 + j_2] += 1
                            z[2 * i_3 + j_3] += 1

                            z_key = tuple(z)

                            if z_key in printed_z:
                                continue

                            printed_z.add(z_key)

                            result = results[index][0].detach().cpu()

                            print(
                                f"({x_1}, {y_1}) & "
                                f"{z} & "
                                f"{result:.4f} \\\\"
                            )

        print("===================================\n")



