import torch
from torch import nn


# TODO Rewrite evaluation code
class Evaluator:
    def __init__(self):
        pass

    # def evaluate_model(
    #         model: nn.Module,
    #         dataloader: torch.utils.data.DataLoader
    # ):
    #     """
    #     Evaluate model over the dataloader.
    #
    #     Returns a dict:
    #     {
    #         'objective': float,
    #         'avg_regret': float,
    #         'max_regret': float
    #     }
    #     """
    #     device = self.device
    #     model.eval()
    #     self.model = model
    #
    #     total_objective = 0.0
    #     total_regret = torch.zeros(self.players_num, device=device)
    #     total_batches = 0
    #
    #     with torch.no_grad():
    #         for batch in dataloader:
    #             self._set_sample(batch)
    #
    #             # --- objective ---
    #             objective = self._get_objective()
    #             total_objective += objective.item()
    #
    #             # --- compute regrets ---
    #             # For each i, compare truthful vs misreport where only i deviates.
    #             regrets_per_player = self._get_regrets()
    #             total_regret += regrets_per_player
    #             total_batches += 1
    #
    #     # aggregate
    #     avg_objective = total_objective / total_batches
    #     avg_regret_per_player = (total_regret / total_batches).cpu().numpy()
    #     max_regret = avg_regret_per_player.max()
    #
    #     return {
    #         "objective": avg_objective,
    #         "avg_regret": avg_regret_per_player.mean(),
    #         "max_regret": max_regret,
    #         "regret_per_player": avg_regret_per_player
    #     }
