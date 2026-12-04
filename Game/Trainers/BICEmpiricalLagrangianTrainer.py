import torch

from Game.Trainers.EmpiricalLagrangianTrainer import ReportStrategy, EmpiricalLagrangianTrainer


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
                if self.report_strategy is ReportStrategy.SELF_REPORT
                else self.next_player_base.clone()
            )

            # Replace each player's own report
            for i in range(self.players_num):
                reports_with_misreports[:, i, :, i] = misreports_prime[:, i, :]

            # Concatenate independent and player reports
            # Shape: (L, n, K, 2*n)
            model_input = torch.cat(
                [reports_with_misreports, self.independent_base],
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
            if self.report_strategy is ReportStrategy.SELF_REPORT
            else self.next_player_base.clone()
        )

        misreport_base = honest_base.clone()

        # Replace each player's own report
        for i in range(n):
            misreport_base[:, i, :, i] = misreports_prime[:, i, :]

        # Build model inputs: (L, n, K, 2*n)
        honest_input = torch.cat(
            [honest_base, self.independent_base],
            dim=-1
        ).reshape(-1, 2 * n)

        misreport_input = torch.cat(
            [misreport_base, self.independent_base],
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
            if self.report_strategy is ReportStrategy.SELF_REPORT
            else self.next_player_base.clone()
        )

        # Concatenate independent and player reports: (L, n, K, 2*n)
        model_input = torch.cat(
            [honest_base, self.independent_base],
            dim=-1
        )

        # Evaluate all samples in one batch: (L*n*K, n)
        outcomes = self.model(
            model_input.reshape(-1, 2 * n)
        ).reshape(L, n, self.K, n)


        # Planner utility for each sample: (L, n, K)
        planner_util = (
                outcomes * self.true_base
        ).sum(dim=-1)
        return planner_util.mean()

    def _get_regrets_binary(self):
        n = self.players_num
        L = self.L
        players = torch.arange(n, device=self.device)

        # Honest reports: (L, n, K, n)
        honest_base = (
            self.for_player_base.clone()
            if self.report_strategy is ReportStrategy.SELF_REPORT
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
                [reports, self.independent_base],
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

    def _get_regrets_sample(self):
        n = self.players_num
        L = self.L
        players = torch.arange(n, device=self.device)

        # Honest reports: (L, n, K, n)
        honest_base = (
            self.for_player_base.clone()
            if self.report_strategy is ReportStrategy.SELF_REPORT
            else self.next_player_base.clone()
        )

        # Possible misreports between 0 and 1
        misreport_values = torch.linspace(
            0,
            1,
            self.resolution,
            device=self.device,
            dtype=honest_base.dtype
        )

        # Create misreport profiles: (resolution, L, n, K, n)
        misreport_base = honest_base.unsqueeze(0).expand(
            self.resolution, -1, -1, -1, -1
        ).clone()

        # Replace each player's own report with every possible misreport
        for i in range(n):
            misreport_base[:, :, i, :, i] = misreport_values.view(
                self.resolution, 1, 1
            )

        def evaluate(reports):
            model_input = torch.cat(
                [reports, self.independent_base.unsqueeze(0).expand(
                    self.resolution, -1, -1, -1, -1
                )],
                dim=-1
            ).reshape(-1, 2 * n)

            return self.model(model_input).reshape(
                self.resolution, L, n, self.K, n
            )

        # Evaluate all possible misreports
        outcomes = evaluate(misreport_base)

        # Extract each player's own utility: (resolution, L, n, K)
        player_indices = players.view(
            1, 1, n, 1, 1
        ).expand(self.resolution, L, n, self.K, 1)

        utilities = outcomes.gather(
            4, player_indices
        ).squeeze(-1)

        # Average over K: (resolution, L, n)
        utilities = utilities.mean(dim=3)

        # Maximum utility across possible misreports: (L, n)
        u_mis = utilities.max(dim=0).values

        # Truthful outcomes
        truthful_input = torch.cat(
            [honest_base, self.independent_base],
            dim=-1
        ).reshape(-1, 2 * n)

        outcomes_truth = self.model(truthful_input).reshape(
            L, n, self.K, n
        )

        u_truth = outcomes_truth.gather(
            3,
            players.view(1, n, 1, 1).expand(L, n, self.K, 1)
        ).squeeze(-1).mean(dim=2)

        # Average regret across L
        regrets_per_player = (u_mis - u_truth).mean(dim=0)

        return regrets_per_player
