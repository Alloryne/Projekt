import abc
from abc import abstractmethod, ABC
from Game.Trainers.EmpiricalLagrangianTrainer import ReportStrategy

import torch
from torch.utils.data import Dataset


class AbstractReportGeneration(abc.ABC):
    @abstractmethod
    def get_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        return torch.rand_like(true_values)

    @abstractmethod
    def get_inverse_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        return true_values


class CorrectReportGeneration(AbstractReportGeneration):
    def get_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        return true_values.clone()

    def get_inverse_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        return true_values.clone()


class ConstantChanceReportGeneration(AbstractReportGeneration):
    def __init__(self, accuracy, **kwargs):
        self.accuracy = accuracy

    def _get_false_values(self, true_values: torch.Tensor) -> torch.Tensor:
        return torch.rand_like(true_values)

    def get_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        false_values = self._get_false_values(true_values)
        flip = torch.rand_like(true_values) < (1.0 - self.accuracy)
        reports = torch.where(flip, false_values, true_values)
        return reports

    def get_inverse_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        false_values = self._get_false_values(true_values)
        flip = torch.rand_like(true_values) < (1.0 - self.accuracy)
        reports = torch.where(flip, false_values, true_values)
        return reports


class InvertValueReportGeneration(ConstantChanceReportGeneration):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

    def _get_false_values(self, true_values: torch.Tensor) -> torch.Tensor:
        return 1.0 - true_values


class ContinousErrorReportGeneration(AbstractReportGeneration):
    def __init__(self,
                 error_dist: torch.distributions.Distribution,
                 **kwargs):
        super().__init__(kwargs)
        self.error_dist = error_dist

    def get_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        errors = self.error_dist.sample(true_values.shape)
        reports = true_values + errors
        torch.clamp(reports, min=-0., max=1.)
        return reports

    # TODO better implementation of this method
    def get_inverse_reports(self, true_values: torch.Tensor) -> torch.Tensor:
        errors = self.error_dist.sample(true_values.shape)
        reports = true_values + errors
        torch.clamp(reports, min=-0., max=1.)
        return reports


class Game(Dataset, ABC):
    """
        Abstract Dataset that represents a game and gives samples for training an BIC mechanism..
        It stores the number of players, distribution of player valuations.
        It returns the true valuations, valuations reported to the players
        and independent reports of valuations.
        """

    def __init__(self, dataset_size: int, players_num: int,
                 real_values_dist: torch.distributions.Distribution,
                 independent_report_generation: AbstractReportGeneration,
                 for_player_report_generation: AbstractReportGeneration,
                 report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
                 for_next_player_report_generation: AbstractReportGeneration = CorrectReportGeneration()):
        self.dataset_size = dataset_size
        self.players_num = players_num
        self.real_values_dist = real_values_dist
        self.for_player_report_generation = for_player_report_generation
        self.independent_report_generation = independent_report_generation
        self.report_strategy = report_strategy
        self.for_next_player_report_generation = (
            for_next_player_report_generation
        )

    @abstractmethod
    def _generate_data(self):
        pass

    def __len__(self) -> int:
        return self.dataset_size


class DSICGame(Game):
    """
    Abstract Dataset that represents a game and gives samples for training an BIC mechanism..
    It stores the number of players, distribution of player valuations.
    It returns the true valuations, valuations reported to the players
    and independent reports of valuations.
    """

    def __init__(self, dataset_size: int, players_num: int, real_values_dist: torch.distributions.Distribution,
                 independent_report_generation: AbstractReportGeneration,
                 for_player_report_generation: AbstractReportGeneration,
                 report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
                 for_next_player_report_generation: AbstractReportGeneration = CorrectReportGeneration()):
        super().__init__(dataset_size, players_num, real_values_dist, independent_report_generation,
                         for_player_report_generation, report_strategy, for_next_player_report_generation)
        self._generate_data()

    def _generate_data(self):
        self.true_values = self.real_values_dist.sample(
            (self.dataset_size, self.players_num)
        )
        self.for_player_reports = self.for_player_report_generation.get_reports(self.true_values)
        self.independent_reports = self.independent_report_generation.get_reports(self.true_values)
        if self.report_strategy == ReportStrategy.OTHER_REPORT:
            next_player_values = torch.roll(
                self.true_values, shifts=-1, dims=-1
            )
            self.for_next_player_reports = (
                self.for_next_player_report_generation.get_reports(
                    next_player_values
                )
            )

    def __getitem__(self, idx: int):
        if self.report_strategy == ReportStrategy.OTHER_REPORT:
            return {
                "true_values": self.true_values[idx],
                "for_player_reports": self.for_player_reports[idx],
                "for_next_player_reports": self.for_next_player_reports[idx],
                "independent_reports": self.independent_reports[idx],
            }

        return {
            "true_values": self.true_values[idx],
            "for_player_reports": self.for_player_reports[idx],
            "independent_reports": self.independent_reports[idx],
        }


class BICGame(Game):
    """
    Abstract Dataset that represents a game and gives samples for training an BIC mechanism.
    It stores the number of players, distribution of player valuations.
    It returns the true valuations, valuations reported to the players
    and independent reports of valuations.
    """

    def __init__(self, dataset_size: int, players_num: int, real_values_dist: torch.distributions.Distribution,
                 independent_report_generation: AbstractReportGeneration,
                 for_player_report_generation: AbstractReportGeneration,
                 report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
                 for_next_player_report_generation: AbstractReportGeneration = CorrectReportGeneration(),
                 subbatch_size: int = 512
                 ):
        super().__init__(dataset_size, players_num, real_values_dist, independent_report_generation,
                         for_player_report_generation, report_strategy, for_next_player_report_generation)
        self.subbatch_size = subbatch_size
        self._generate_data()

    def _generate_data(self):
        n, B = self.players_num, self.subbatch_size

        self.true_base = self.real_values_dist.sample(
                (self.dataset_size, n, self.subbatch_size, n)
            )
        self.for_player_base = self.for_player_report_generation.get_reports(self.true_base)
        self.independent_base = self.independent_report_generation.get_reports(self.true_base)
        if self.report_strategy == ReportStrategy.OTHER_REPORT:
            next_player_base = torch.roll(
                self.true_base, shifts=-1, dims=-1
            )
            self.for_next_player_base = (
                self.for_next_player_report_generation.get_reports(
                    next_player_base
                )
            )

        # Prepare sample properly for other functions
        # Shape of reports: (B, n), first dimension is the batch dimension,
        # second is the player receiving report.
        # Shape of creted samples is (n, B, B, n)
        # First dimension is the player for whom the sample is used to calculate regret
        # The second dimension is from which batched sample we take the value of reports received by them
        # The third is batch dimension, fourth the player dimension of the tensor sent to mechanism.

        D = self.dataset_size
        S = self.subbatch_size

        device = self.for_player_base.device

        # Indices
        d = torch.arange(D, device=device)[:, None, None]
        i = torch.arange(n, device=device)[None, :, None]
        s = torch.arange(S, device=device)[None, None, :]

        # Diagonal player indices
        players = torch.arange(n, device=device)

        # Helper: apply generation methods to flattened batches
        def generate(method, values):
            return method(values.reshape(-1)).reshape_as(values)

        if self.report_strategy == ReportStrategy.SELF_REPORT:

            # Repeat initial player reports across the subbatch
            player_reports = self.for_player_base[:, players, 0, players]

            player_reports = player_reports.unsqueeze(-1).expand(-1, -1, S)

            self.for_player_base[d, i, s, i] = player_reports

            # Generate true values and independent reports
            true_values = generate(
                self.for_player_report_generation.get_inverse_reports,
                player_reports
            )

            self.true_base[d, i, s, i] = true_values

            independent_reports = generate(
                self.independent_report_generation.get_reports,
                true_values
            )

            self.independent_base[d, i, s, i] = independent_reports


        elif self.report_strategy == ReportStrategy.OTHER_REPORT:

            next_players = (players + 1) % n
            previous_players = (players - 1) % n

            # Get initial diagonal reports
            player_reports = self.for_player_base[:, players, 0, players]
            next_player_reports = self.for_next_player_base[:, players, 0, players]

            player_reports = player_reports.unsqueeze(-1).expand(-1, -1, S)
            next_player_reports = next_player_reports.unsqueeze(-1).expand(-1, -1, S)

            # Repeat initial reports across the subbatch
            self.for_player_base[d, i, s, i] = player_reports
            self.for_next_player_base[d, i, s, i] = next_player_reports

            # Generate true values for the current player
            true_values = generate(
                self.for_player_report_generation.get_inverse_reports,
                player_reports
            )

            self.true_base[d, i, s, i] = true_values

            # Generate independent reports for the current player
            independent_reports = generate(
                self.independent_report_generation.get_reports,
                true_values
            )

            self.independent_base[d, i, s, i] = independent_reports

            # Generate true values for the next player
            next_true_values = generate(
                self.for_next_player_report_generation.get_inverse_reports,
                next_player_reports
            )

            self.true_base[d, i, s, next_players[None, :, None]] = next_true_values

            # Generate player reports for the next player
            next_player_reports = generate(
                self.for_player_report_generation.get_reports,
                next_true_values
            )

            self.for_player_base[d, i, s, next_players[None, :, None]] = next_player_reports

            # Generate independent reports for the next player
            next_independent_reports = generate(
                self.independent_report_generation.get_reports,
                next_true_values
            )

            self.independent_base[d, i, s, next_players[None, :, None]] = next_independent_reports

            # Generate reports for the previous player
            previous_player_reports = generate(
                self.for_next_player_report_generation.get_reports,
                true_values
            )

            self.for_next_player_base[d, i, s, previous_players[None, :, None]] = previous_player_reports

    def __getitem__(self, idx: int):
        if self.report_strategy == ReportStrategy.OTHER_REPORT:
            return {
                "true_base": self.true_base[idx],
                "for_player_base": self.for_player_base[idx],
                "for_next_player_base": self.for_next_player_base[idx],
                "independent_base": self.independent_base[idx],
            }

        return {
            "true_base": self.true_base[idx],
            "for_player_base": self.for_player_base[idx],
            "independent_base": self.independent_base[idx],
        }


class EPICGame(Game):
    """
    Abstract Dataset that represents a game and gives samples for training an EPIC mechanism.
    It stores the number of players, distribution of player valuations.
    It returns the true valuations, valuations reported to the players
    and independent reports of valuations.
    """

    def __init__(self, dataset_size: int, players_num: int, real_values_dist: torch.distributions.Distribution,
                 independent_report_generation: AbstractReportGeneration,
                 for_player_report_generation: AbstractReportGeneration,
                 report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
                 for_next_player_report_generation: AbstractReportGeneration = CorrectReportGeneration(),
                 subbatch_size: int = 128
                 ):
        super().__init__(dataset_size, players_num, real_values_dist, independent_report_generation,
                         for_player_report_generation, report_strategy, for_next_player_report_generation)
        self.subbatch_size = subbatch_size
        self._generate_data()

    def _generate_data(self):
        self.true_values = self.real_values_dist.sample(
            (self.dataset_size, self.players_num)
        )
        self.for_player_reports = self.for_player_report_generation.get_reports(self.true_values)
        if self.report_strategy == ReportStrategy.OTHER_REPORT:
            next_player_values = torch.roll(
                self.true_values, shifts=-1, dims=-1
            )
            self.for_next_player_reports = (
                self.for_next_player_report_generation.get_reports(
                    next_player_values
                )
            )

        self.independent_reports = (
            self.independent_report_generation.get_reports(
                self.true_values.unsqueeze(-1).repeat(1, 1, self.subbatch_size)
            )
        )


    def __len__(self) -> int:
        return self.dataset_size

    def __getitem__(self, idx: int):
        if self.report_strategy == ReportStrategy.OTHER_REPORT:
            return {
                "true_values": self.true_values[idx],
                "for_player_reports": self.for_player_reports[idx],
                "for_next_player_reports": self.for_next_player_reports[idx],
                "independent_reports": self.independent_reports[idx],
            }

        return {
            "true_values": self.true_values[idx],
            "for_player_reports": self.for_player_reports[idx],
            "independent_reports": self.independent_reports[idx],
        }
