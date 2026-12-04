import torch
import torch.nn as nn
import numpy as np

from itertools import product
from math import factorial
from scipy.optimize import linprog

from Game.Trainers.Trainer import ReportStrategy


class OptimalRelaxedBICPeerReviewMechanism(nn.Module):

    def __init__(
            self,
            players_num=3,
            report_strategy: ReportStrategy = ReportStrategy.OTHER_REPORT,
            independent_report_accuracy=0.7,
            for_player_report_accuracy=1,
            next_player_report_accuracy=1,
    ):
        super().__init__()

        self.players_num = players_num
        self.report_strategy = report_strategy

        ip = independent_report_accuracy
        fp = for_player_report_accuracy
        np_ = next_player_report_accuracy

        Q = ip * np_ - (1 - ip) * (1 - np_)

        if abs(Q) < 1e-12:
            raise ValueError(
                "Q must be nonzero for the Lemma 10 aggregate constraint."
            )

        self.register_buffer("Q", torch.tensor(float(Q)))

        # --------------------------------------------------
        # Probability distribution U(z)
        # --------------------------------------------------

        def u(z_0_0, z_0_1, z_1_0, z_1_1):

            m = self.players_num - 1

            return (
                0.5 ** m
                * Q ** (z_1_1 + z_0_0)
                * (1 - Q) ** (z_0_1 + z_1_0)
                * factorial(m)
                / (
                    factorial(z_0_0)
                    * factorial(z_0_1)
                    * factorial(z_1_0)
                    * factorial(z_1_1)
                )
            )

        self.u = u

        # --------------------------------------------------
        # Solve for rho
        # --------------------------------------------------

        rho = self._solve_rho(Q)

        # --------------------------------------------------
        # Store rho as a tensor for fast inference
        #
        # rho_table[z00, z01, z10, z11, x, y]
        # --------------------------------------------------

        N = players_num

        rho_table = torch.zeros(
            (N, N, N, N, 2, 2),
            dtype=torch.float64,
        )

        for (x, y, z00, z01, z10, z11), value in rho.items():

            rho_table[
                z00, z01, z10, z11, x, y
            ] = value

        self.register_buffer("rho_table", rho_table)

    # ======================================================
    # State enumeration
    # ======================================================

    @staticmethod
    def _get_states(k):

        return [
            (z00, z01, z10, k - z00 - z01 - z10)
            for z00 in range(k + 1)
            for z01 in range(k - z00 + 1)
            for z10 in range(k - z00 - z01 + 1)
        ]

    # ======================================================
    # Solve the linear feasibility problem
    # ======================================================

    def _solve_rho(self, Q):

        N = self.players_num

        states = self._get_states(N - 1)

        # Variables: rho(x, y, z)
        variables = [
            (x, y, *z)
            for x, y in product(range(2), repeat=2)
            for z in states
        ]

        index = {
            variable: i
            for i, variable in enumerate(variables)
        }

        num_vars = len(variables)

        # --------------------------------------------------
        # Fixed values from Lemma 10
        # --------------------------------------------------

        fixed = {}

        def set_fixed(x, y, z, value):

            key = (x, y, *z)

            if key in fixed and not np.isclose(fixed[key], value):
                raise ValueError(
                    f"Conflicting constraints for {key}"
                )

            fixed[key] = value

        for z in states:

            z00, z01, z10, z11 = z

            # 1. If z01 = 0
            if z01 == 0:

                if z00 > 0:
                    set_fixed(
                        1, 1, z,
                        1 / (z11 + 1)
                    )

                if z11 > 0:
                    set_fixed(
                        0, 0, z,
                        0
                    )

            # 2. If z11 = 0
            if z11 == 0:

                if z01 > 0:
                    set_fixed(
                        1, 0, z,
                        0
                    )

                if z10 > 0:
                    set_fixed(
                        0, 1, z,
                        1 / (z01 + 1)
                    )

            # 3. If z01 = z11 = 0
            if z01 == 0 and z11 == 0:

                if z00 > 0:
                    set_fixed(
                        1, 0, z,
                        1 / (z10 + 1)
                    )

                if z10 > 0:
                    set_fixed(
                        0, 0, z,
                        0
                    )

        # --------------------------------------------------
        # Equality constraints
        # --------------------------------------------------

        A_eq = []
        b_eq = []

        # Normalization:
        #
        # sum z_xy * rho(x,y,z-e_xy) = 1
        #
        # for every z in S4(N)

        for z in self._get_states(N):

            row = np.zeros(num_vars)

            for x, y, k in [
                (0, 0, 0),
                (0, 1, 1),
                (1, 0, 2),
                (1, 1, 3),
            ]:

                count = z[k]

                if count == 0:
                    continue

                reduced = list(z)
                reduced[k] -= 1

                key = (x, y, *reduced)

                row[index[key]] += count

            A_eq.append(row)
            b_eq.append(1.0)

        # --------------------------------------------------
        # Aggregate constraint from Lemma 10
        # --------------------------------------------------

        row = np.zeros(num_vars)

        for z in states:

            z00, z01, z10, z11 = z

            if z01 > 0:

                key = (1, 1, *z)

                row[index[key]] += self.u(*z)

        target = (
            Q**2 * 2**N
            + (1 - Q) * Q**N
            - Q * (1 + Q)**N
        ) / (
            N * 2**(N - 1) * Q**2
        )

        A_eq.append(row)
        b_eq.append(target)

        # --------------------------------------------------
        # Bounds: 0 <= rho <= 1
        # --------------------------------------------------

        bounds = [(0.0, 1.0)] * num_vars

        for key, value in fixed.items():

            if not 0 <= value <= 1:
                raise ValueError(
                    f"Invalid probability constraint: {key} = {value}"
                )

            bounds[index[key]] = (value, value)

        # --------------------------------------------------
        # Solve
        # --------------------------------------------------

        result = linprog(
            c=np.zeros(num_vars),
            A_eq=np.asarray(A_eq),
            b_eq=np.asarray(b_eq),
            bounds=bounds,
            method="highs",
        )

        if not result.success:

            raise RuntimeError(
                "Could not find a feasible relaxed BIC mechanism.\n"
                f"Players: {N}\n"
                f"Q: {Q}\n"
                f"Solver message: {result.message}"
            )

        rho = {
            key: float(result.x[i])
            for i, key in enumerate(variables)
        }

        return rho

    # ======================================================
    # Forward
    # ======================================================

    def forward(self, x):

        n = self.players_num

        if x.shape[-1] != 2 * n:
            raise ValueError(
                f"Expected {2*n} input features, got {x.shape[-1]}"
            )

        a = x[..., :n]
        b = x[..., n:]

        if self.report_strategy is ReportStrategy.OTHER_REPORT:
            a = a.roll(1, dims=-1)

        # Each player's own reports
        own = torch.stack((a, b), dim=-1)

        # --------------------------------------------------
        # Count other players' report pairs
        # --------------------------------------------------

        z = []

        report_pairs = [
            (0, 0),
            (0, 1),
            (1, 0),
            (1, 1),
        ]

        for i in range(n):

            others = torch.cat(
                (
                    own[..., :i, :],
                    own[..., i + 1:, :],
                ),
                dim=-2,
            )

            counts = torch.stack(
                [
                    (
                        (others == x.new_tensor([u, v]))
                        .all(dim=-1)
                    ).sum(dim=-1)
                    for u, v in report_pairs
                ],
                dim=-1,
            )

            z.append(counts)

        z = torch.stack(z, dim=-2)

        # --------------------------------------------------
        # Calculate rho(x_i, y_i, z_i)
        # --------------------------------------------------

        z = z.long()
        own_indices = own.long()

        device = x.device

        rho_table = self.rho_table.to(device)

        probabilities = rho_table[
            z[..., 0].to(device),
            z[..., 1].to(device),
            z[..., 2].to(device),
            z[..., 3].to(device),
            own_indices[..., 0].to(device),
            own_indices[..., 1].to(device),
        ]

        probabilities = probabilities.to(dtype=x.dtype)

        # --------------------------------------------------
        # Verify normalization
        # --------------------------------------------------

        if not torch.allclose(
            probabilities.sum(dim=-1),
            torch.ones_like(probabilities[..., 0]),
            atol=1e-6,
        ):
            raise ValueError(
                "Allocation probabilities do not sum to one."
            )

        # --------------------------------------------------
        # Verify symmetry
        # --------------------------------------------------

        for i in range(n):

            for j in range(i + 1, n):

                same_reports = (
                    own[..., i, :] == own[..., j, :]
                ).all(dim=-1)

                if not torch.allclose(
                    probabilities[..., i][same_reports],
                    probabilities[..., j][same_reports],
                    atol=1e-6,
                ):
                    raise ValueError(
                        "Symmetry violated: agents with identical "
                        "reports received different allocation probabilities."
                    )

        return probabilities
