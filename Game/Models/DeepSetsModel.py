import torch
import torch.nn as nn

from Game.Trainers.Trainer import ReportStrategy


class DeepSetsModel(nn.Module):
    def __init__(
        self,
        players_num,
        hidden_dim=64,
        phi_layers=4,
        rho_layers=4,
        activation=nn.ReLU,
        report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
    ):
        super().__init__()

        self.report_strategy = report_strategy
        self.players_num = players_num

        def make_mlp(input_dim, output_dim, num_layers):
            layers = []

            for i in range(num_layers):
                in_dim = input_dim if i == 0 else hidden_dim
                layers.append(nn.Linear(in_dim, hidden_dim))
                layers.append(activation())

            layers.append(nn.Linear(hidden_dim, output_dim))

            return nn.Sequential(*layers)

        self.phi = make_mlp(2, hidden_dim, phi_layers)

        self.rho = make_mlp(
            2 * hidden_dim,
            1,
            rho_layers
        )

    def forward(self, x):

        # x: (batch_size, 2 * players_num)
        n = self.players_num

        if x.shape[-1] != 2 * n:
            raise ValueError(
                f"Expected {2 * n} input features, got {x.shape[-1]}"
            )

        # Reports from players (player i gives ith report)
        a = x[:, :n]
        # Independent reports on players (ith report on ith player)
        b = x[:, n:]

        # We want to pair the independent report on ith player
        # with the player report on the ith player, so
        # in the case that players report on the next player,
        # we have to roll the player reports.
        if self.report_strategy is ReportStrategy.OTHER_REPORT:
            a = a.roll(1, dims=1)

        # Individual player representations
        pairs = torch.stack((a, b), dim=-1)

        h = self.phi(pairs)

        # Global representation
        g = h.sum(dim=1, keepdim=True)

        # Combine individual and global representations
        g = g.expand_as(h)

        # Individual logits
        logits = self.rho(torch.cat((h, g), dim=-1))

        logits = logits.squeeze(-1)

        # Probabilities summing to one
        return torch.softmax(logits, dim=-1)
