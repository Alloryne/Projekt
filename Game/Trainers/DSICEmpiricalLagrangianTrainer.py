import torch

from Game.Trainers.EmpiricalLagrangianTrainer import EmpiricalLagrangianTrainer, ReportStrategy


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

        if self.report_strategy is ReportStrategy.SELF_REPORT:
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
                [reports_with_misreports, independent],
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

        if self.report_strategy is ReportStrategy.SELF_REPORT:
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
            [reports_with_misreports, independent],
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
            [honest_reports, self.independent_reports],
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

    def _get_regrets_binary(self) -> torch.Tensor:
        n = self.players_num

        if self.report_strategy is ReportStrategy.SELF_REPORT:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        # Truthful outcomes: (B, n)
        truth_input = torch.cat(
            [honest_reports, self.independent_reports],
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
        input_0 = torch.cat([reports_0, independent], dim=-1)
        outcomes_0 = self.model(input_0.reshape(-1, 2 * n)).reshape(n, self.B, n)

        # Evaluate all one misreports: (n, B, n)
        input_1 = torch.cat([reports_1, independent], dim=-1)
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

    def _get_regrets_sample(self) -> torch.Tensor:
        n = self.players_num

        if self.resolution < 2:
            raise ValueError("resolution must be at least 2")

        if self.report_strategy is ReportStrategy.SELF_REPORT:
            honest_reports = self.for_player_reports
        else:
            honest_reports = self.next_player_reports

        # Truthful outcomes: (B, n)
        truth_input = torch.cat(
            [honest_reports, self.independent_reports],
            dim=-1
        )
        outcomes_truth = self.model(truth_input)

        # Generate possible misreports between 0 and 1
        misreport_values = torch.linspace(
            0, 1, self.resolution,
            device=self.device,
            dtype=honest_reports.dtype
        )

        # Shape: (resolution, n, B, n)
        reports = honest_reports.unsqueeze(0).unsqueeze(0).expand(
            self.resolution, n, -1, -1
        ).clone()

        # Replace each player's report with every possible misreport
        for i in range(n):
            reports[:, i, :, i] = misreport_values.unsqueeze(1)

        # Expand independent reports: (resolution, n, B, n)
        independent = self.independent_reports.unsqueeze(0).unsqueeze(0).expand(
            self.resolution, n, -1, -1
        )

        # Evaluate all misreport profiles
        inputs = torch.cat([reports, independent], dim=-1)
        outcomes = self.model(
            inputs.reshape(-1, 2 * n)
        ).reshape(self.resolution, n, self.B, n)

        # Extract each player's own utility: (resolution, n, B)
        player_indices = torch.arange(
            n, device=self.device
        ).view(1, n, 1, 1).expand(self.resolution, n, self.B, 1)

        utilities = outcomes.gather(3, player_indices).squeeze(-1)

        # Maximum utility over all possible misreports: (n, B)
        u_mis = utilities.max(dim=0).values

        # Truthful utility: (n, B)
        u_truth = outcomes_truth.T

        # Mean regret for each player
        return (u_mis - u_truth).mean(dim=1)