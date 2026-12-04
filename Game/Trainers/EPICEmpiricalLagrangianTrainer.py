import torch

from Game.Trainers.EmpiricalLagrangianTrainer import EmpiricalLagrangianTrainer, ReportStrategy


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

        if self.report_strategy is ReportStrategy.SELF_REPORT:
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
                [player_reports, independent],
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

        if self.report_strategy is ReportStrategy.SELF_REPORT:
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
                reports_with_misreports.unsqueeze(1).expand(-1, K, -1, -1),
                independent,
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
                honest_reports.unsqueeze(0).expand(K, -1, -1).
                self.independent_reports.permute(2, 0, 1),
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
            if self.report_strategy is ReportStrategy.SELF_REPORT
            else self.next_player_reports
        )

        # Independent reports: (K, L, n)
        independent = self.independent_reports.permute(2, 0, 1)

        # Expand truthful reports: (K, L, n)
        honest = honest_reports.unsqueeze(0).expand(K, -1, -1)

        # Model input: (K*L, 2*n)
        model_input = torch.cat(
            [honest, independent],
            dim=-1
        ).reshape(K * L, 2 * n)

        # Model output: (K, L, n)
        outcomes = self.model(model_input).reshape(K, L, n)

        # Expand true reports: (K, L, n)
        true_reports = self.true_reports.unsqueeze(0).expand(K, -1, -1)

        # Planner utility
        planner_util = (outcomes * true_reports).sum(dim=-1)

        return planner_util.mean()

    def _get_regrets_binary(self) -> torch.Tensor:
        n = self.players_num
        L = self.L
        K = self.K

        honest_reports = (
            self.for_player_reports
            if self.report_strategy is ReportStrategy.SELF_REPORT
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
            [honest, independent[0]],
            dim=-1
        ).reshape(K * L, 2 * n)

        # (K, L, n)
        outcomes_truth = self.model(truth_input).reshape(K, L, n)

        # Expand zero and one reports: (n, K, L, n)
        reports_0 = reports_0.unsqueeze(1).expand(-1, K, -1, -1)
        reports_1 = reports_1.unsqueeze(1).expand(-1, K, -1, -1)

        # Misreport model inputs: (n, K, L, 2*n)
        input_0 = torch.cat([reports_0, independent], dim=-1)
        input_1 = torch.cat([reports_1, independent], dim=-1)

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

    def _get_regrets_sample(self) -> torch.Tensor:
        n = self.players_num
        L = self.L
        K = self.K

        honest_reports = (
            self.for_player_reports
            if self.report_strategy is ReportStrategy.SELF_REPORT
            else self.next_player_reports
        )

        players = torch.arange(n, device=self.device)

        # Possible misreports between 0 and 1
        misreport_values = torch.linspace(
            0,
            1,
            self.resolution,
            device=self.device,
            dtype=honest_reports.dtype
        )

        # Independent reports: (K, L, n)
        independent = self.independent_reports.permute(2, 0, 1)

        # Truthful reports: (K, L, n)
        honest = honest_reports.unsqueeze(0).expand(K, -1, -1)

        # Truthful model evaluation
        truth_input = torch.cat(
            [honest, independent],
            dim=-1
        ).reshape(K * L, 2 * n)

        outcomes_truth = self.model(truth_input).reshape(K, L, n)

        # Create misreport profiles: (resolution, n, K, L, n)
        reports = honest_reports.unsqueeze(0).unsqueeze(0).expand(
            self.resolution, n, K, L, n
        ).clone()

        # Replace each player's own report with every possible misreport
        for i in range(n):
            reports[:, i, :, :, i] = misreport_values.view(
                self.resolution, 1, 1, 1
            )

        # Expand independent reports: (resolution, n, K, L, n)
        independent = independent.unsqueeze(0).unsqueeze(0).expand(
            self.resolution, n, -1, -1, -1, -1
        )

        # Evaluate all deviations
        model_input = torch.cat(
            [reports, independent],
            dim=-1
        ).reshape(-1, 2 * n)

        outcomes = self.model(model_input).reshape(
            self.resolution, n, K, L, n
        )

        # Extract each player's own utility: (resolution, n, K, L)
        indices = players.view(1, n, 1, 1, 1).expand(
            self.resolution, n, K, L, 1
        )

        utilities = outcomes.gather(4, indices).squeeze(-1)

        # Best deviation over resolution: (n, K, L)
        u_mis = utilities.max(dim=0).values

        # Truthful utility: (n, K, L)
        u_truth = outcomes_truth.permute(2, 0, 1)

        # Average over K and L
        return (u_mis - u_truth).mean(dim=(1, 2))
