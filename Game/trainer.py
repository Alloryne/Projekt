from enum import Enum
from typing import Callable, Optional
import abc
from abc import abstractmethod

import torch
import torch.nn as nn
from tqdm import tqdm


class ReportStrategy(Enum):
    SELF_REPORT = 1
    OTHER_REPORT = 2


class EmpiricalLagrangianTrainer(abc.ABC):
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
            model: nn.Module,
            rho_scheduler: Callable[[int], float],
            players_num: int = 2,
            gamma: float = 1e-1,
            eta: float = 1e-1,
            train_misreports_optimization_loops: int = 100,
            eval_misreports_optimization_loops: int = 0,
            q_number: int = 1,
            device: Optional[torch.device] = None,
            report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT
    ):
        self.players_num = players_num
        self.rho_scheduler = rho_scheduler
        self.gamma = gamma
        self.eta = eta
        self.train_misreport_optimization_loops = train_misreports_optimization_loops
        self.eval_misreport_optimization_loops = eval_misreports_optimization_loops
        self.q_number = q_number
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.report_strategy = report_strategy

        self.model = model
        self.model.to(self.device)
        self.lambda_vec = torch.zeros(players_num, device=self.device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.eta)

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
    def _binary_get_regrets(self):
        return torch.zeros(self.players_num, device=self.device)

    @abstractmethod
    def _get_objective(
            self,
    ) -> torch.Tensor:
        if self.next_player_reports is None:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        # Construct model input: (B, 2*n)
        model_input = torch.cat(
            [self.independent_reports, honest_reports],
            dim=-1
        )

        # Model output: (B, n)
        outcomes = self.model(model_input)

        # Planner utility: (B,)
        planner_util = (outcomes * self.true_reports).sum(dim=1)

        return planner_util.mean()
    
    def _train_one_epoch(self, dataloader: torch.utils.data.DataLoader, epoch_num=0):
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

        pbar = tqdm(dataloader, desc=f"Epoch {epoch_num}")

        for batch in pbar:
            self._set_sample(
                batch
            )

            rho_t = self.rho_scheduler(t)

            # 6-10 inner loop optimize misreports
            misreports_prime = self._optimize_misreports(
                self.train_misreport_optimization_loops,
            )

            # 11-13 Compute regret gradient
            # For the gradient of regret wrt w, we compute a scalar equal to the mean regret across batch
            regrets_per_player = self._get_regrets_from_misreports(misreports_prime)

            # 14-15 Compute Lagrangian gradient and update w
            # Build Lagrangian scalar: -objective + sum_i lambda_i * pos(regret_i) + (rho/2) * pos(regret_i)^2
            objective = self._get_objective()
            pos_regrets = torch.clamp(regrets_per_player, min=0.0)
            lagrangian = -objective + (self.lambda_vec * pos_regrets).sum() + 0.5 * rho_t * (pos_regrets ** 2).sum()

            # gradient step on w (we use optimiser)
            self.optimizer.zero_grad()
            lagrangian.backward()
            self.optimizer.step()

            # 16-20 Update Lagrange multipliers once in Q iterations
            if (t % self.q_number) == 0:
                # compute tilde_rgti(w_{t+1}) — here we use pos_regrets evaluated at new w (approx),
                # for simplicity we reuse pos_regrets computed above which used current model parameters
                # For a closer match you'd recompute regrets after the w update.
                self.lambda_vec = self.lambda_vec + rho_t * pos_regrets.detach()

            pbar.set_postfix({
                'objective': f"{objective.item():.4f}",
                'lagrangian': f"{lagrangian.item():.4f}",
                'max_regret': f"{pos_regrets.max().item():.4f}",
                'lambda_max': f"{self.lambda_vec.max().item():.4f}"
            })

            # store metrics for return
            metrics_list.append({
                'objective': f"{objective.item():.4f}",
                'lagrangian': lagrangian.item(),
                'max_regret': pos_regrets.max().item(),
                'lambda_max': self.lambda_vec.max().item()
            })

            t += 1

        return metrics_list

    def train(self, model, dataloader, epoch_n: int):
        """
        Train for epoch_n epochs (each epoch loops over dataloader once).
        """

        self.model = model
        self.model.to(self.device)
        self.lambda_vec = torch.zeros(self.players_num, device=self.device)
        self.optimizer = torch.optim.SGD(self.model.parameters(), lr=self.eta)

        metrics_list_total = []
        for epoch_num in range(epoch_n):
            metrics_list = self._train_one_epoch(dataloader, epoch_num=epoch_num)
            metrics_list_total.append(metrics_list)

        return metrics_list_total

    def _implement_evaluate_model(
            self,
            model: nn.Module,
            dataloader: torch.utils.data.DataLoader,
            get_regrets
    ):
        """
        Evaluate model over the dataloader.

        Returns a dict:
        {
            'objective': float,
            'avg_regret': float,
            'max_regret': float
        }
        """
        device = self.device
        model.eval()
        self.model = model

        total_objective = 0.0
        total_regret = torch.zeros(self.players_num, device=device)
        total_batches = 0

        with torch.no_grad():
            for batch in dataloader:
                self._set_sample(batch)

                # --- objective ---
                objective = self._get_objective()
                total_objective += objective.item()

                # --- compute regrets ---
                # For each i, compare truthful vs misreport where only i deviates.

                misreports_prime = self._optimize_misreports(
                    self.eval_misreport_optimization_loops,
                )

                regrets_per_player = get_regrets(misreports_prime)
                total_regret += regrets_per_player
                total_batches += 1

        # aggregate
        avg_objective = total_objective / total_batches
        avg_regret_per_player = (total_regret / total_batches).cpu().numpy()
        max_regret = avg_regret_per_player.max()

        return {
            "objective": avg_objective,
            "avg_regret": avg_regret_per_player.mean(),
            "max_regret": max_regret,
            "regret_per_player": avg_regret_per_player
        }

    def evaluate_model(
            self,
            model: nn.Module,
            dataloader: torch.utils.data.DataLoader,
    ):
        return self._implement_evaluate_model(
            model=model,
            dataloader=dataloader,
            get_regrets=self._get_regrets_from_misreports
        )

    def binary_evaluate_model(
            self,
            model: nn.Module,
            dataloader: torch.utils.data.DataLoader,
    ):
        return self._implement_evaluate_model(
            model=model,
            dataloader=dataloader,
            get_regrets=(lambda x: self._binary_get_regrets())
        )


class DSICEmpiricalLagrangianTrainer(EmpiricalLagrangianTrainer):
    """
    Trainer for training a DSIC approximating planner objective-maximising mechanism
    for selecting a winner.
    """
    def __init__(
            self,
            **kwargs
    ):
        super().__init__(**kwargs)

    def _set_sample(
            self,
            batch
    ):
        super()._set_sample(batch)

    def _optimize_misreports(
            self,
            misreport_optimization_loops: int,
    ) -> torch.Tensor:

        B, n = self.B, self.players_num
        players = torch.arange(n, device=self.device)

        if self.next_player_reports is None:
            honest_reports = self.for_player_reports.clone()
        else:
            honest_reports = self.next_player_reports.clone()

        # One misreport per sample and player: (B, n)
        misreports_prime = torch.rand_like(
            honest_reports,
            requires_grad=True
        )

        for _ in range(misreport_optimization_loops):

            if misreports_prime.grad is not None:
                misreports_prime.grad = None

            # Create a separate report profile for each player: (n, B, n)
            reports_with_misreports = honest_reports.unsqueeze(0).repeat(n, 1, 1)

            # Replace each player's own report
            for i in range(n):
                reports_with_misreports[i, :, i] = misreports_prime[:, i]

            # Expand independent reports for all players: (n, B, n)
            independent = self.independent_reports.unsqueeze(0).expand(n, -1, -1)

            # Construct model inputs: (n, B, 2*n)
            model_input = torch.cat(
                [independent, reports_with_misreports],
                dim=-1
            )

            # Evaluate all players and samples in one call: (n, B, n)
            outcomes = self.model(
                model_input.reshape(n * B, 2 * n)
            ).reshape(n, B, n)

            # Extract each player's own utility: (n, B)
            utils = outcomes.gather(
                dim=2,
                index=players.view(n, 1, 1).expand(n, B, 1)
            ).squeeze(-1)

            scalar = utils.sum()
            scalar.backward()

            with torch.no_grad():
                if misreports_prime.grad is None:
                    break

                misreports_prime += self.gamma * misreports_prime.grad

        return misreports_prime.detach()

    def _get_regrets_from_misreports(
            self,
            misreports_prime
    ) -> torch.Tensor:

        n = self.players_num
        B = self.B
        players = torch.arange(n, device=self.device)

        if self.next_player_reports is None:
            honest_reports = self.for_player_reports.clone()
        else:
            honest_reports = self.next_player_reports.clone()

        # Construct one misreport profile per player: (n, B, n)
        reports_with_misreports = honest_reports.unsqueeze(0).expand(n, -1, -1).clone()

        # Replace each player's own report
        for i in range(n):
            reports_with_misreports[i, :, i] = misreports_prime[:, i]

        # Expand independent reports: (n, B, n)
        independent = self.independent_reports.unsqueeze(0).expand(n, -1, -1)

        # Evaluate all misreport profiles in one model call
        misreport_input = torch.cat(
            [independent, reports_with_misreports],
            dim=-1
        ).reshape(n * B, 2 * n)

        misreport_outcomes = self.model(misreport_input).reshape(n, B, n)

        # Extract each player's own utility: (n, B)
        u_mis = misreport_outcomes.gather(
            dim=2,
            index=players.view(n, 1, 1).expand(n, B, 1)
        ).squeeze(-1)

        # Evaluate truthful reports once: (B, n)
        truth_input = torch.cat(
            [self.independent_reports, honest_reports],
            dim=-1
        )

        truth_outcomes = self.model(truth_input)

        # Extract each player's truthful utility: (n, B)
        u_truth = truth_outcomes[:, players].T

        # Mean regret for each player: (n,)
        regrets_per_player = (u_mis - u_truth).mean(dim=1)

        return regrets_per_player

    def _get_objective(
            self,
    ) -> torch.Tensor:
        if self.next_player_reports is None:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        # Construct model input: (B, 2*n)
        model_input = torch.cat(
            [self.independent_reports, honest_reports],
            dim=-1
        )

        # Model output: (B, n)
        outcomes = self.model(model_input)

        # Planner utility: (B,)
        planner_util = (outcomes * self.true_reports).sum(dim=1)

        return planner_util.mean()

    def _binary_get_regrets(self) -> torch.Tensor:
        n = self.players_num

        if self.next_player_reports is None:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        # Truthful outcomes: (B, n)
        truth_input = torch.cat(
            [self.independent_reports, honest_reports],
            dim=-1
        )
        outcomes_truth = self.model(truth_input)

        # Create zero and one misreport profiles: (n, B, n)
        reports_0 = honest_reports.unsqueeze(0).expand(n, -1, -1).clone()
        reports_1 = honest_reports.unsqueeze(0).expand(n, -1, -1).clone()

        players = torch.arange(n, device=self.device)

        for i in range(n):
            reports_0[i, :, i] = 0
            reports_1[i, :, i] = 1

        # Expand independent reports: (n, B, n)
        independent = self.independent_reports.unsqueeze(0).expand(n, -1, -1)

        # Evaluate all zero misreports: (n, B, n)
        input_0 = torch.cat([independent, reports_0], dim=-1)
        outcomes_0 = self.model(input_0.reshape(-1, 2 * n)).reshape(n, self.B, n)

        # Evaluate all one misreports: (n, B, n)
        input_1 = torch.cat([independent, reports_1], dim=-1)
        outcomes_1 = self.model(input_1.reshape(-1, 2 * n)).reshape(n, self.B, n)

        # Extract each player's own utility: (n, B)
        player_indices = players.view(n, 1, 1).expand(n, self.B, 1)

        u_0 = outcomes_0.gather(2, player_indices).squeeze(-1)
        u_1 = outcomes_1.gather(2, player_indices).squeeze(-1)

        # Truthful utility for each player: (n, B)
        u_truth = outcomes_truth.T

        # Maximum binary misreport utility and mean regret
        u_mis = torch.maximum(u_0, u_1)

        return (u_mis - u_truth).mean(dim=1)


class BICEmpiricalLagrangianTrainer(EmpiricalLagrangianTrainer):
    """
    Trainer for training a BIC approximating planner objective-maximising mechanism
    for selecting a winner.
    """

    def __init__(
            self,
            **kwargs,
    ):
        super().__init__(**kwargs)

    def _set_sample(
            self,
            batch
    ):
        self.true_base = batch['true_base'].to(self.device)
        self.for_player_base = batch['for_player_base'].to(self.device)
        self.independent_base = batch['independent_base'].to(self.device)
        self.next_player_base = batch.get('for_next_player_base')
        self.next_player_base = self.next_player_base.to(
            self.device) if self.next_player_base is not None else None

        self.L = self.true_base.shape[0]
        self.K = self.true_base.shape[2]


    def _optimize_misreports(
            self,
            misreport_optimization_loops: int
    ) -> torch.Tensor:
        """
        For each sample in batch for each player calculates misreports maximising regret.
        A player misreport is a vector that maximizes interim regret:
        expected loss of utility when reporting truthfully, compared to when reporting optimally without knowledge
        of other players' reports (measured as expectation).
        :param misreport_optimization_loops:
        self.independent_reports: vector that has the independent reports, shape (B, n)
        self.for_player_reports: vector that has the reports for players, shape (B, n)
        :return: a tensor of size (B, n), for each player and batched game
        this is a misreport that maximises expected utility over all games where the player gets the value
        from the batched game.
        """
        n = self.players_num
        L = self.L

        misreports_prime = torch.rand(
            (L, n, self.K),
            device=self.device,
            requires_grad=True
        )

        for _ in range(misreport_optimization_loops):

            if misreports_prime.grad is not None:
                misreports_prime.grad.zero_()

            reports_with_misreports = (
                self.for_player_base.clone()
                if self.next_player_base is None
                else self.next_player_base.clone()
            )

            # Replace each player's own report
            for i in range(self.players_num):
                reports_with_misreports[:, i, :, i] = misreports_prime[:, i, :]

            # Concatenate independent and player reports
            # Shape: (L, n, K, 2*n)
            model_input = torch.cat(
                [self.independent_base, reports_with_misreports],
                dim=-1
            )

            # Evaluate all samples simultaneously
            # Shape: (L*n*K, 2*n)
            model_input = model_input.reshape(-1, 2 * n)

            # Model output: (L*n*K, n)
            outcomes = self.model(model_input)

            # Reshape: (L, n, K, n)
            outcomes = outcomes.reshape(L, n, self.K, n)

            # Extract each player's own allocation
            # Shape: (L, n, K)
            utils = outcomes.diagonal(dim1=1, dim2=3)

            scalar = utils.sum()
            scalar.backward()

            with torch.no_grad():
                if misreports_prime.grad is None:
                    break

                misreports_prime += self.gamma * misreports_prime.grad

        return misreports_prime.detach()

    def _get_regrets_from_misreports(
            self,
            misreports_prime,
    ) -> torch.Tensor:

        n = self.players_num
        L = self.L
        players = torch.arange(n, device=self.device)

        # Construct truthful and misreport report tensors: (L, n, K, n)
        honest_base = (
            self.for_player_base.clone()
            if self.next_player_base is None
            else self.next_player_base.clone()
        )

        misreport_base = honest_base.clone()

        # Replace each player's own report
        for i in range(n):
            misreport_base[:, i, :, i] = misreports_prime[:, i, :]

        # Build model inputs: (L, n, K, 2*n)
        honest_input = torch.cat(
            [self.independent_base, honest_base],
            dim=-1
        ).reshape(-1, 2 * n)

        misreport_input = torch.cat(
            [self.independent_base, misreport_base],
            dim=-1
        ).reshape(-1, 2 * n)

        # Evaluate both cases
        honest_outcomes = self.model(honest_input).reshape(L, n, self.K, n)
        misreport_outcomes = self.model(misreport_input).reshape(L, n, self.K, n)

        # Extract each player's own utility: (L, n, K)
        player_indices = players.view(1, n, 1, 1).expand(L, n, self.K, 1)

        u_truth = honest_outcomes.gather(
            dim=3,
            index=player_indices
        ).squeeze(-1)

        u_mis = misreport_outcomes.gather(
            dim=3,
            index=player_indices
        ).squeeze(-1)

        # Average over L and K, leaving one regret per player
        regrets_per_player = (u_mis - u_truth).mean(dim=(0, 2))

        return regrets_per_player

    def _get_objective(self) -> torch.Tensor:
        n = self.players_num
        L = self.L

        honest_base = (
            self.for_player_base.clone()
            if self.next_player_base is None
            else self.next_player_base.clone()
        )

        # Concatenate independent and player reports: (L, n, K, 2*n)
        model_input = torch.cat(
            [self.independent_base, honest_base],
            dim=-1
        )

        print(model_input)

        # Evaluate all samples in one batch: (L*n*K, n)
        outcomes = self.model(
            model_input.reshape(-1, 2 * n)
        ).reshape(L, n, self.K, n)


        # Planner utility for each sample: (L, n, K)
        planner_util = (
                outcomes * self.true_base
        ).sum(dim=-1)
        return planner_util.mean()

    def _binary_get_regrets(self):
        n = self.players_num
        L = self.L
        players = torch.arange(n, device=self.device)

        # Honest reports: (L, n, K, n)
        honest_base = (
            self.for_player_base.clone()
            if self.next_player_base is None
            else self.next_player_base.clone()
        )

        misreport_base_0 = honest_base.clone()
        misreport_base_1 = honest_base.clone()

        # Set each player's own report to 0 or 1
        for i in range(n):
            misreport_base_0[:, i, :, i] = 0
            misreport_base_1[:, i, :, i] = 1

        def evaluate(reports):
            model_input = torch.cat(
                [self.independent_base, reports],
                dim=-1
            ).reshape(-1, 2 * n)

            # (L, n, K, n)
            return self.model(model_input).reshape(L, n, self.K, n)

        outcomes_truth = evaluate(honest_base)
        outcomes_0 = evaluate(misreport_base_0)
        outcomes_1 = evaluate(misreport_base_1)

        # Extract each player's own utility: (L, n, K)
        player_indices = players.view(1, n, 1, 1).expand(L, n, self.K, 1)

        u_truth = outcomes_truth.gather(3, player_indices).squeeze(-1)
        u_0 = outcomes_0.gather(3, player_indices).squeeze(-1)
        u_1 = outcomes_1.gather(3, player_indices).squeeze(-1)

        # Average over K, then choose the best binary misreport for each (L, player)
        u_mis = torch.maximum(
            u_0.mean(dim=2),
            u_1.mean(dim=2)
        )

        regrets_per_player = (u_mis - u_truth.mean(dim=2)).mean(dim=0)

        return regrets_per_player


class EPICEmpiricalLagrangianTrainer(EmpiricalLagrangianTrainer):
    """
    Trainer for training a EPIC approximating planner objective-maximising mechanism
    for selecting a winner.
    """

    def __init__(
            self,
            **kwargs
    ):
        super().__init__(**kwargs)

    def _set_sample(
            self,
            batch
    ):
        super()._set_sample(batch)

        self.L = self.independent_reports.shape[0]
        self.K = self.independent_reports.shape[2]

    def _optimize_misreports(
            self,
            misreport_optimization_loops: int,
    ) -> torch.Tensor:

        n = self.players_num
        L = self.L
        K = self.K

        if self.next_player_reports is None:
            honest_reports = self.for_player_reports.clone()
        else:
            honest_reports = self.next_player_reports.clone()

        # Initialize misreports: (L, n)
        misreports_prime = torch.rand_like(
            honest_reports,
            requires_grad=True
        )

        players = torch.arange(n, device=self.device)

        for _ in range(misreport_optimization_loops):

            misreports_prime.grad = None

            # Create one report profile per player: (n, L, n)
            reports_with_misreports = honest_reports.unsqueeze(0).expand(
                n, -1, -1
            ).clone()

            for i in range(n):
                reports_with_misreports[i, :, i] = misreports_prime[:, i]

            # Independent reports: (K, L, n)
            independent = self.independent_reports.permute(2, 0, 1)

            # Expand independent reports: (n, K, L, n)
            independent = independent.unsqueeze(0).expand(n, -1, -1, -1)

            # Expand player reports: (n, K, L, n)
            player_reports = reports_with_misreports.unsqueeze(1).expand(
                -1, K, -1, -1
            )

            # Model input: (n, K, L, 2*n)
            model_input = torch.cat(
                [independent, player_reports],
                dim=-1
            )

            # Evaluate all players and K subbatches simultaneously
            outcomes = self.model(
                model_input.reshape(-1, 2 * n)
            ).reshape(n, K, L, n)

            # Extract each player's own utility: (n, K, L)
            player_indices = players.view(n, 1, 1, 1).expand(
                n, K, L, 1
            )

            utils = outcomes.gather(
                dim=3,
                index=player_indices
            ).squeeze(-1)

            # Average over K: (n, L)
            utils = utils.mean(dim=1)

            # Sum over players and samples
            scalar = utils.sum()
            scalar.backward()

            with torch.no_grad():
                if misreports_prime.grad is None:
                    break

                misreports_prime += self.gamma * misreports_prime.grad

        return misreports_prime.detach()

    def _get_regrets_from_misreports(
            self,
            misreports_prime
    ) -> torch.Tensor:

        n = self.players_num
        L = self.L
        K = self.K

        if self.next_player_reports is None:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        players = torch.arange(n, device=self.device)

        # Create one report profile per player: (n, L, n)
        reports_with_misreports = honest_reports.unsqueeze(0).expand(
            n, -1, -1
        ).clone()

        for i in range(n):
            reports_with_misreports[i, :, i] = misreports_prime[:, i]

        # Independent reports: (K, L, n)
        independent = self.independent_reports.permute(2, 0, 1)

        # Expand to (n, K, L, n)
        independent = independent.unsqueeze(0).expand(n, -1, -1, -1)

        # Misreport inputs: (n, K, L, 2*n)
        misreport_input = torch.cat(
            [
                independent,
                reports_with_misreports.unsqueeze(1).expand(-1, K, -1, -1)
            ],
            dim=-1
        )

        # Evaluate all misreports: (n, K, L, n)
        outcomes_mis = self.model(
            misreport_input.reshape(-1, 2 * n)
        ).reshape(n, K, L, n)

        # Extract each player's own utility: (n, K, L)
        player_indices = players.view(n, 1, 1, 1).expand(n, K, L, 1)

        u_mis = outcomes_mis.gather(
            dim=3,
            index=player_indices
        ).squeeze(-1)

        # Truthful inputs: (K, L, 2*n)
        truth_input = torch.cat(
            [
                self.independent_reports.permute(2, 0, 1),
                honest_reports.unsqueeze(0).expand(K, -1, -1)
            ],
            dim=-1
        )

        # Evaluate truthful reports: (K, L, n)
        outcomes_truth = self.model(
            truth_input.reshape(-1, 2 * n)
        ).reshape(K, L, n)

        # Rearrange truthful utilities to (n, K, L)
        u_truth = outcomes_truth.permute(2, 0, 1)

        # Average regret over K and L for each player
        regrets_per_player = (u_mis - u_truth).mean(dim=(1, 2))

        return regrets_per_player

    def _get_objective(self) -> torch.Tensor:
        n = self.players_num
        L = self.L
        K = self.K

        honest_reports = (
            self.for_player_reports
            if self.next_player_reports is None
            else self.next_player_reports
        )

        # Independent reports: (K, L, n)
        independent = self.independent_reports.permute(2, 0, 1)

        # Expand truthful reports: (K, L, n)
        honest = honest_reports.unsqueeze(0).expand(K, -1, -1)

        # Model input: (K*L, 2*n)
        model_input = torch.cat(
            [independent, honest],
            dim=-1
        ).reshape(K * L, 2 * n)

        # Model output: (K, L, n)
        outcomes = self.model(model_input).reshape(K, L, n)

        # Expand true reports: (K, L, n)
        true_reports = self.true_reports.unsqueeze(0).expand(K, -1, -1)

        # Planner utility
        planner_util = (outcomes * true_reports).sum(dim=-1)

        return planner_util.mean()

    def _binary_get_regrets(self) -> torch.Tensor:
        n = self.players_num
        L = self.L
        K = self.K

        honest_reports = (
            self.for_player_reports
            if self.next_player_reports is None
            else self.next_player_reports
        )

        players = torch.arange(n, device=self.device)

        # Create zero and one misreport profiles: (n, L, n)
        reports_0 = honest_reports.unsqueeze(0).expand(n, -1, -1).clone()
        reports_1 = honest_reports.unsqueeze(0).expand(n, -1, -1).clone()

        for i in range(n):
            reports_0[i, :, i] = 0
            reports_1[i, :, i] = 1

        # Independent reports: (K, L, n)
        independent = self.independent_reports.permute(2, 0, 1)

        # Expand independent reports: (n, K, L, n)
        independent = independent.unsqueeze(0).expand(n, -1, -1, -1)

        # Truthful reports: (K, L, n)
        honest = honest_reports.unsqueeze(0).expand(K, -1, -1)

        # Truthful model evaluation
        truth_input = torch.cat(
            [independent[0], honest],
            dim=-1
        ).reshape(K * L, 2 * n)

        # (K, L, n)
        outcomes_truth = self.model(truth_input).reshape(K, L, n)

        # Expand zero and one reports: (n, K, L, n)
        reports_0 = reports_0.unsqueeze(1).expand(-1, K, -1, -1)
        reports_1 = reports_1.unsqueeze(1).expand(-1, K, -1, -1)

        # Misreport model inputs: (n, K, L, 2*n)
        input_0 = torch.cat([independent, reports_0], dim=-1)
        input_1 = torch.cat([independent, reports_1], dim=-1)

        # Evaluate all deviations
        outcomes_0 = self.model(
            input_0.reshape(n * K * L, 2 * n)
        ).reshape(n, K, L, n)

        outcomes_1 = self.model(
            input_1.reshape(n * K * L, 2 * n)
        ).reshape(n, K, L, n)

        # Extract each player's own utility: (n, K, L)
        indices = players.view(n, 1, 1, 1).expand(n, K, L, 1)

        u_0 = outcomes_0.gather(3, indices).squeeze(-1)
        u_1 = outcomes_1.gather(3, indices).squeeze(-1)

        # Truthful utility: (n, K, L)
        u_truth = outcomes_truth.permute(2, 0, 1)

        # Best binary deviation
        u_mis = torch.maximum(u_0, u_1)

        # Average over K and L
        return (u_mis - u_truth).mean(dim=(1, 2))
