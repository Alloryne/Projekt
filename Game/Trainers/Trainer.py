from enum import Enum
from typing import Callable, Optional
import abc
from abc import abstractmethod

import torch
import torch.nn as nn


class ReportStrategy(Enum):
    SELF_REPORT = 1
    OTHER_REPORT = 2


class Trainer(abc.ABC):
    """
    Generic trainer
    """

    def __init__(
            self,
            model: nn.Module,
            rho_scheduler: Callable[[int], float] = lambda t: 1,
            players_num: int = 2,
            gamma: float = 2e-2,
            learning_rate: float = 2e-2,
            device: Optional[torch.device] = None,
            report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
            q_number: int = 5,
            stop_on_zero_regret: bool = False,
            regret_tolerance: float = 1e-10,
    ):
        self.players_num = players_num
        self.rho_scheduler = rho_scheduler
        self.gamma = gamma
        self.learning_rate = learning_rate
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.report_strategy = report_strategy
        self.q_number = q_number

        self.model = model
        self.model.to(self.device)
        self.lambda_vec = None
        self.optimizer = None
        self.scheduler = None
        self.dataloader = None
        self.stop_on_zero_regret = stop_on_zero_regret
        self.regret_tolerance = regret_tolerance

    @abstractmethod
    def _train_one_epoch(self, epoch_num=0):
        return []

    def _set_constants(self):
        """
        This method calculates and sets all the constants used in the training
        and is overloaded in subclasses.
        """
        pass

    def train(self, model, epoch_n: int, dataloader: Optional[torch.utils.data.DataLoader] = None):
        """
        Train for epoch_n epochs (each epoch loops over dataloader once).
        """

        self.model = model
        self.model.to(self.device)
        self.lambda_vec = torch.zeros(self.players_num, device=self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.scheduler = torch.optim.lr_scheduler.ExponentialLR(
            self.optimizer,
            gamma=0.9997
        )
        self.dataloader = dataloader or None

        metrics_list_total = []

        self._set_constants()
        for epoch_num in range(epoch_n):
            metrics_list = self._train_one_epoch(epoch_num=epoch_num)
            metrics_list_total.append(metrics_list)

            if self.stop_on_zero_regret and metrics_list and epoch_num > 0.3 * epoch_n:
                max_regret = max(
                    float(metrics['max_regret'])
                    for metrics in metrics_list
                )
                if max_regret <= self.regret_tolerance:
                    print(
                        f"Stopping training at epoch {epoch_num + 1}: "
                        f"max regret = {max_regret:.10e}"
                    )
                    break

        return metrics_list_total
