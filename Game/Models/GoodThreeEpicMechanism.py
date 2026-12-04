import torch
import torch.nn as nn

from Game.Trainers.Trainer import ReportStrategy


class GoodThreeEpicMechanism(nn.Module):

    def __init__(
        self,
        players_num=3,
        report_strategy: ReportStrategy = ReportStrategy.SELF_REPORT,
        independent_report_accuracy=0.7,
        for_player_report_accuracy=1
    ):
        super().__init__()

        if players_num != 3:
            raise ValueError("This mechanism requires exactly 3 agents.")

        self.players_num = players_num
        self.report_strategy = report_strategy

        ip = independent_report_accuracy
        fp = for_player_report_accuracy
        Q = ip * fp - (1 - ip) * (1 - fp)
        self.register_buffer("Q", torch.tensor(float(Q)))

    def forward(self, x):

        n = self.players_num

        if x.shape[-1] != 2 * n:
            raise ValueError(
                f"Expected {2 * n} input features, got {x.shape[-1]}"
            )

        a = x[:, :n]
        b = x[:, n:]

        if self.report_strategy is ReportStrategy.OTHER_REPORT:
            a = a.roll(1, dims=1)

        # Each agent's own report pair
        own = torch.stack((a, b), dim=-1)

        # Count other agents' report pairs
        z = []

        for i in range(n):
            others = torch.cat(
                (own[:, :i], own[:, i + 1:]),
                dim=1,
            )

            counts = torch.stack([
                (
                    (others == x.new_tensor([u, v]))
                    .all(dim=-1)
                ).sum(dim=1)
                for u, v in [(0, 0), (0, 1), (1, 0), (1, 1)]
            ], dim=-1)

            z.append(counts)

        z = torch.stack(z, dim=1)

        q = self.Q.to(dtype=x.dtype, device=x.device)

        t1 = torch.clamp(
            (2 * q - 1) / (1 - q).square(),
            max=1.0,
        )

        t2 = torch.clamp(
            2 * (1 - q).square() / q.square(),
            max=1.0,
        )

        # Allocation values and assignment tracking
        probabilities = torch.zeros(
            (x.shape[0], n),
            dtype=x.dtype,
            device=x.device,
        )

        assigned = torch.zeros(
            (x.shape[0], n),
            dtype=torch.bool,
            device=x.device,
        )

        def matches(own_pair, counts):
            return (
                    (own == x.new_tensor(own_pair)).all(dim=-1)
                    &
                    (z == x.new_tensor(counts)).all(dim=-1)
            )

        def assign(mask, value):
            probabilities[mask] = value
            assigned[mask] = True

        # (0, 1, (1, 0, 0, 1))
        assign(
            matches((0, 1), (1, 0, 0, 1)),
            1.0 / 3.0 - t1 / 6.0,
        )

        # (0, 1, (0, 1, 0, 1))
        assign(
            matches((0, 1), (0, 1, 0, 1)),
            1.0 / 3.0,
        )

        # (0, 0, (1, 0, 1, 0))
        assign(
            matches((0, 0), (1, 0, 1, 0)),
            1.0 / 3.0 + t2 / 6.0,
        )

        # (0, 1, (0, 0, 1, 1))
        assign(
            matches((0, 1), (0, 0, 1, 1)),
            1.0 / 3.0 - t1 / 6.0,
        )

        # (0, 1, (0, 0, 0, 2))
        assign(
            matches((0, 1), (0, 0, 0, 2)),
            1.0 / 3.0,
        )

        # (0, 0, (0, 0, 2, 0))
        assign(
            matches((0, 0), (0, 0, 2, 0)),
            2.0 / 3.0 + t1 / 3.0,
        )

        # --------------------------------------------------
        # Lexicographic priority
        # --------------------------------------------------

        has_independent_one = (b == 1).any(dim=1, keepdim=True)

        lexicographic_zero = has_independent_one & (b == 0)

        probabilities[lexicographic_zero] = 0.0
        assigned[lexicographic_zero] = True

        # --------------------------------------------------
        # Complete the allocation using symmetry
        # --------------------------------------------------

        for batch_idx in range(x.shape[0]):

            unset = ~assigned[batch_idx]
            unset_indices = torch.where(unset)[0]

            if len(unset_indices) == 0:
                continue

            # All unset agents must have identical reports
            unset_reports = own[batch_idx, unset_indices]

            if not torch.all(unset_reports == unset_reports[0]):
                raise ValueError(
                    f"Cannot determine allocation for batch {batch_idx}: "
                    "multiple unset agents have different reports."
                )

            # Calculate remaining probability
            remaining = 1.0 - probabilities[batch_idx].sum()

            # Equal allocation to symmetric agents
            share = remaining / len(unset_indices)

            probabilities[batch_idx, unset_indices] = share

            assigned[batch_idx, unset_indices] = True

        # --------------------------------------------------
        # Verify probability constraints
        # --------------------------------------------------

        if (probabilities < -1e-6).any():
            raise ValueError("Negative allocation probability detected.")

        if (probabilities > 1.0 + 1e-6).any():
            raise ValueError("Allocation probability exceeds 1.")

        if not torch.allclose(
                probabilities.sum(dim=1),
                torch.ones_like(probabilities[:, 0]),
                atol=1e-6,
        ):
            raise ValueError("Allocation probabilities do not sum to one.")

        # --------------------------------------------------
        # Verify symmetry
        # --------------------------------------------------

        for i in range(n):
            for j in range(i + 1, n):

                same_reports = (own[:, i] == own[:, j]).all(dim=-1)

                if not torch.allclose(
                        probabilities[same_reports, i],
                        probabilities[same_reports, j],
                        atol=1e-6,
                ):
                    raise ValueError(
                        "Symmetry violated: agents with identical reports "
                        "received different allocation probabilities."
                    )

        return probabilities
    