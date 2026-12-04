import torch
import torch.nn as nn

from Game.Models import DeepSetsModel
from Game.Trainers.Trainer import ReportStrategy


class CachedDeepSetsModel(DeepSetsModel):

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        self.register_buffer(
            "pair_lookup",
            torch.tensor([
                [0., 0.],
                [0., 1.],
                [1., 0.],
                [1., 1.],
            ]),
            persistent=False,
        )

        self.register_buffer(
            "phi_cache",
            torch.empty(0),
            persistent=False,
        )

        self._cache_versions = None

    def get_phi_cache(self):
        versions = tuple(
            p._version for p in self.phi.parameters()
        )

        if versions != self._cache_versions:
            self.phi_cache = self.phi(self.pair_lookup)
            self._cache_versions = versions

        return self.phi_cache

    def forward(self, x):

        n = self.players_num

        if x.shape[-1] != 2 * n:
            raise ValueError(
                f"Expected {2 * n} input features, got {x.shape[-1]}"
            )

        a = x[:, :n]
        b = x[:, n:]

        if self.report_strategy is ReportStrategy.OTHER_REPORT:
            a = a.roll(1, dim=1)

        pairs = torch.stack((a, b), dim=-1)

        # Map binary pairs to indices 0, 1, 2, 3
        indices = (
            pairs[..., 0].long() * 2
            + pairs[..., 1].long()
        )

        # Only four phi evaluations, regardless of player count
        h_lookup = self.get_phi_cache()

        h = h_lookup[indices]

        # Global representation
        g = h.sum(dim=1, keepdim=True)
        g = g.expand_as(h)

        # Individual logits
        logits = self.rho(torch.cat((h, g), dim=-1))
        logits = logits.squeeze(-1)

        return torch.softmax(logits, dim=-1)