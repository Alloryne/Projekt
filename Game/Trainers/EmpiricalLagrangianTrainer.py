from enum import Enum
from typing import Callable, Optional
from abc import abstractmethod

import torch
import torch.nn as nn
from tqdm import tqdm

from Game.Trainers.Trainer import Trainer, ReportStrategy


class GetRegretsMode(Enum):
    GRADIENT_DESCENT = 0
    BINARY = 1
    SAMPLE = 2
    BINARY_EXACT = 3


class EmpiricalLagrangianTrainer(Trainer):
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

    def __init__(self, model: nn.Module, rho_scheduler: Callable[[int], float], players_num: int = 2,
                 gamma: float = 2e-2, learning_rate: float = 2e-2, train_misreports_optimization_loops: int = 100,
                 eval_misreports_optimization_loops: int = 0, q_number: int = 1, device: Optional[torch.device] = None,
                 report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
                 get_regrets_mode: GetRegretsMode = GetRegretsMode.GRADIENT_DESCENT, resolution: int = 100):
        super().__init__(model, rho_scheduler, players_num, gamma, learning_rate, device, report_strategy, q_number)
        self.train_misreport_optimization_loops = train_misreports_optimization_loops
        self.eval_misreport_optimization_loops = eval_misreports_optimization_loops

        self.get_regrets_mode = get_regrets_mode
        self.resolution = resolution

    @abstractmethod
    def _set_sample(
            self,
            batch
    ):
        self.true_reports = batch['true_values'].to(self.device)
        self.for_player_reports = batch['for_player_reports'].to(self.device)
        self.independent_reports = batch['independent_reports'].to(self.device)
        self.next_player_reports = batch.get('for_next_player_reports')
        self.next_player_reports = (
            self.next_player_reports.to(self.device)) if self.next_player_reports is not None else None

        self.B = self.for_player_reports.shape[0]

    @abstractmethod
    def _optimize_misreports(
            self,
            misreport_optimization_loops: int,
    ) -> torch.Tensor:
        misreports_prime = torch.rand_like(self.for_player_reports, device=self.device, requires_grad=True)
        return misreports_prime.detach()

    @abstractmethod
    def _get_regrets_from_misreports(
            self,
            misreports_prime
    ) -> torch.Tensor:
        return torch.zeros(self.players_num, device=self.device)

    @abstractmethod
    def _get_regrets_binary(self):
        return torch.zeros(self.players_num, device=self.device)

    @abstractmethod
    def _get_regrets_sample(self):
        return torch.zeros(self.players_num, device=self.device)

    def _get_objective_exact(self):
        return torch.zeros(self.players_num, device=self.device)

    @abstractmethod
    def _get_objective(
            self,
    ) -> torch.Tensor:
        if self.report_strategy is ReportStrategy.SELF_REPORT:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        # Construct model input: (B, 2*n)
        model_input = torch.cat(
            [honest_reports, self.independent_reports],
            dim=-1
        )

        # Model output: (B, n)
        outcomes = self.model(model_input)

        # Planner utility: (B,)
        planner_util = (outcomes * self.true_reports).sum(dim=1)

        return planner_util.mean()

    def _get_objective_exact_binary(self) -> torch.Tensor:
        if self.report_strategy is ReportStrategy.SELF_REPORT:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        # Construct model input: (B, 2*n)
        model_input = torch.cat(
            [honest_reports, self.independent_reports],
            dim=-1
        )

        # Model output: (B, n)
        outcomes = self.model(model_input)

        # Planner utility: (B,)
        planner_util = (outcomes * self.true_reports).sum(dim=1)

        return planner_util.mean()

    def _get_regrets_stochastic_descent(self):
        # 6-10 inner loop optimize misreports
        misreports_prime = self._optimize_misreports(
            self.train_misreport_optimization_loops,
        )
        misreports_prime = misreports_prime.detach()

        # 11-13 Compute regret gradient
        # For the gradient of regret wrt w, we compute a scalar equal to the mean regret across batch
        regrets_per_player = self._get_regrets_from_misreports(misreports_prime)

        return regrets_per_player

    def set_get_regrets_mode(self, get_regrets_mode: GetRegretsMode = GetRegretsMode.GRADIENT_DESCENT):
        self.get_regrets_mode = get_regrets_mode

    def _get_regrets(self):
        if self.get_regrets_mode is GetRegretsMode.GRADIENT_DESCENT:
            return self._get_regrets_stochastic_descent()
        elif self.get_regrets_mode is GetRegretsMode.BINARY:
            return self._get_regrets_binary()
        elif self.get_regrets_mode is GetRegretsMode.SAMPLE:
            return self._get_regrets_sample()
        raise NotImplementedError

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

        pbar = tqdm(self.dataloader, desc=f"Epoch {epoch_num}")

        for batch in pbar:
            self._set_sample(
                batch
            )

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

            objective_term = -10 * objective

            lagrangian = (
                    objective_term
                    + linear_penalty
                    + quadratic_penalty
            )

            # gradient step on w (we use optimiser)
            self.optimizer.zero_grad()
            lagrangian.backward()
            self.optimizer.step()

            # 16-20 Update Lagrange multipliers once in Q iterations
            if ((t + 1) % self.q_number) == 0:
                # compute tilde_rgti(w_{t+1}) — here we use pos_regrets evaluated at new w (approx),
                # for simplicity we reuse pos_regrets computed above which used current model parameters
                # For a closer match you'd recompute regrets after the w update.
                self.lambda_vec = torch.clamp(
                    self.lambda_vec + rho_epoch * pos_regrets.detach(),
                    min=0.0
                )

            pbar.set_postfix({
                'obj': f'{objective.item():.4f}',
                'linear': f'{linear_penalty.item():.4f}',
                'quad': f'{quadratic_penalty.item():.4f}',
                'max_regret': f'{pos_regrets.max().item():.4f}',
                'lambda': f'{self.lambda_vec.max().item():2f}',
                'rho': f'{rho_epoch:.4f}'
            })

            # store metrics for return
            metrics_list.append({
                'obj': f'{objective.item():.4f}',
                'linear': f'{linear_penalty.item():.4f}',
                'quad': f'{quadratic_penalty.item():.4f}',
                'max_regret': f'{pos_regrets.max().item():.4f}',
                'lambda': f'{self.lambda_vec.max().item():2f}',
                'rho': f'{rho_epoch:.4f}'
            })

            t += 1
        self.scheduler.step()

        return metrics_list
