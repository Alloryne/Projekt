import math
import torch
import torch.nn as nn


class OptimalBICMechanism(nn.Module):
    """
    Optimal anonymous BIC mechanism.

    Input:
        Tensor of shape (2*n,) or (batch_size, 2*n).

        First n entries: self-reports.
        Last n entries: referee reports.

    Output:
        Selection probabilities for the n agents.

    Parameters:
        n: Number of players.
        p: Self-report accuracy.
        r: Independent referee-report accuracy.
    """

    def __init__(
        self,
        n=None,
        p=None,
        r=None,
        *,
        players_num=None,
        self_report_accuracy=None,
        independent_report_accuracy=None
    ):
        super().__init__()

        # Support both naming conventions.
        if n is None:
            n = players_num
        if p is None:
            p = self_report_accuracy
        if r is None:
            r = independent_report_accuracy

        if n is None or p is None or r is None:
            raise ValueError("You must provide n, p and r.")

        self.n = int(n)
        self.p = float(p)
        self.r = float(r)

        if self.n < 2:
            raise ValueError("n must be at least 2.")

        if not (0.5 < self.p <= 1.0):
            raise ValueError("p must satisfy 0.5 < p <= 1.")

        if not (0.0 <= self.r <= 1.0):
            raise ValueError("r must satisfy 0 <= r <= 1.")

        # Probability that the two reports agree.
        self.Q = (
            self.p * self.r
            + (1.0 - self.p) * (1.0 - self.r)
        )

        if not (0.0 < self.Q < 1.0):
            raise ValueError(
                f"Q must be between 0 and 1. Got Q={self.Q}."
            )

        # Calculate the threshold.
        self.r_star = self._compute_r_star()

        # Determine the active regime.
        self.low_precision = self.r < self.r_star

        # Calculate ONLY the parameters used by this regime.
        if self.low_precision:
            self._initialize_alpha()
        else:
            self._initialize_beta()

    # =========================================================
    # Parameter initialization
    # =========================================================

    def _initialize_alpha(self):
        """Calculate alpha parameters for r < r_star."""

        self.alpha_configs = [
            z for z in self._compositions(self.n, 4)
            if z[1] > 0 and z[3] > 0
        ]

        alpha_coeffs = [
            self._alpha_coefficient(z)
            for z in self.alpha_configs
        ]

        alpha_target = self._alpha_target()

        alpha_values = self._solve_box_constraint(
            alpha_coeffs,
            alpha_target,
            "alpha"
        )

        self.register_buffer(
            "alpha_values",
            torch.tensor(alpha_values, dtype=torch.float64)
        )

        self.alpha_index = {
            z: i for i, z in enumerate(self.alpha_configs)
        }

        # Beta parameters are inactive in this regime.
        self.beta_configs = []
        self.beta_index = {}

        self.register_buffer(
            "beta_values",
            torch.empty(0, dtype=torch.float64)
        )

    def _initialize_beta(self):
        """Calculate beta parameters for r >= r_star."""

        self.beta_configs = [
            z for z in self._compositions(self.n, 2)
            if z[0] > 0 and z[1] > 0
        ]

        beta_coeffs = [
            self._beta_coefficient(z)
            for z in self.beta_configs
        ]

        beta_target = self._beta_target()

        beta_values = self._solve_box_constraint(
            beta_coeffs,
            beta_target,
            "beta"
        )

        self.register_buffer(
            "beta_values",
            torch.tensor(beta_values, dtype=torch.float64)
        )

        self.beta_index = {
            z: i for i, z in enumerate(self.beta_configs)
        }

        # Alpha parameters are inactive in this regime.
        self.alpha_configs = []
        self.alpha_index = {}

        self.register_buffer(
            "alpha_values",
            torch.empty(0, dtype=torch.float64)
        )

    # =========================================================
    # Combinatorial utilities
    # =========================================================

    @staticmethod
    def _compositions(total, parts):
        """
        Generate all tuples of nonnegative integers
        whose sum equals total.
        """

        if parts == 1:
            yield (total,)
            return

        for first in range(total + 1):
            for rest in OptimalBICMechanism._compositions(
                total - first, parts - 1
            ):
                yield (first,) + rest

    @staticmethod
    def _multinomial(z):
        """Calculate the multinomial coefficient."""

        n = sum(z)

        denominator = math.prod(
            math.factorial(value) for value in z
        )

        return math.factorial(n) // denominator

    # =========================================================
    # Threshold r_star
    # =========================================================

    def _phi(self, x):
        denominator = (
            1.0
            - x
        )

        if abs(denominator) < 1e-14:
            return float("inf")

        return (2.0 - x) ** self.n / denominator - x * (1.0 - x) ** (self.n - 2)

    def _compute_r_star(self):
        """
        Find x satisfying:

            phi_n(x) = 2**n

        Then calculate:

            r_star = (x + p - 1) / (2*p - 1)
        """

        target = 2.0 ** self.n

        if self.n == 2:
            x_star = 0.5
        else:
            left_bound = 0.5
            right_bound = 1.0 - 1e-10

            steps = 20000
            bracket = None

            previous_x = left_bound
            previous_value = self._phi(previous_x) - target

            for i in range(1, steps + 1):
                x = (
                    left_bound
                    + (right_bound - left_bound) * i / steps
                )

                value = self._phi(x) - target

                if (
                    math.isfinite(previous_value)
                    and math.isfinite(value)
                    and previous_value * value <= 0
                ):
                    bracket = (previous_x, x)
                    break

                previous_x = x
                previous_value = value

            if bracket is None:
                raise ValueError(
                    f"Could not find a root of phi_{self.n}(x) "
                    f"= {target} in [0.5, 1)."
                )

            lo, hi = bracket

            for _ in range(100):
                mid = (lo + hi) / 2.0
                value = self._phi(mid) - target

                if abs(value) < 1e-13:
                    break

                if (self._phi(lo) - target) * value <= 0:
                    hi = mid
                else:
                    lo = mid

            x_star = (lo + hi) / 2.0

        return (
            x_star + self.p - 1.0
        ) / (2.0 * self.p - 1.0)

    # =========================================================
    # Alpha parameters: equation (6)
    # =========================================================

    def _alpha_coefficient(self, z):
        """
        z = (z00, z01, z10, z11)

        Coefficient:

        multinomial(n; z)
        * Q^(z00+z11)
        * (1-Q)^(z01+z10)
        / 2^n
        """

        z00, z01, z10, z11 = z
        Q = self.Q

        return (
            self._multinomial(z)
            * Q ** (z00 + z11)
            * (1.0 - Q) ** (z01 + z10)
            / (2.0 ** self.n)
        )

    def _alpha_target(self):
        """
        Right-hand side of equation (6), using the
        latest transcription:

        ((1-Q)*2^n
         + Q*(1-Q)^(n-1)
         - (2-Q)^n) / 2^n

        Verify the first term against the original paper.
        """

        Q = self.Q
        n = self.n

        return (
            (1.0 - Q) * (2.0 ** n)
            + Q * (1.0 - Q) ** (n - 1)
            - (2.0 - Q) ** n
        ) / (2.0 ** n)

    # =========================================================
    # Beta parameters: equation (7)
    # =========================================================

    def _beta_coefficient(self, z):
        """
        z = (z00, z10)

        Coefficient:

        binomial(n, z00)
        * Q^z00
        * (1-Q)^z10
        / 2^n
        """

        z00, z10 = z
        Q = self.Q

        return (
            math.comb(self.n, z00)
            * Q ** z00
            * (1.0 - Q) ** z10
            / (2.0 ** self.n)
        )

    def _beta_target(self):
        """
        Corrected right-hand side of equation (7):

        ((1-Q)^2 * 2^n
         + Q*(1-Q^n)
         - (1-Q)*(2-Q)^n) / (Q*2^n)
        """

        Q = self.Q
        n = self.n

        return (
            (1.0 - Q) ** 2 * (2.0 ** n)
            + Q * (1.0 - Q ** n)
            - (1.0 - Q) * (2.0 - Q) ** n
        ) / (Q * (2.0 ** n))

    # =========================================================
    # Constraint solver
    # =========================================================

    @staticmethod
    def _solve_box_constraint(coefficients, target, name):
        """
        Solve:

            sum(c_i * x_i) = target

        subject to:

            0 <= x_i <= 1

        Among feasible solutions, choose the one minimizing:

            sum((x_i - 0.5)^2)

        KKT solution:

            x_i = clip(0.5 - lambda*c_i, 0, 1)
        """

        if not coefficients:
            if abs(target) < 1e-12:
                return []

            raise ValueError(
                f"No eligible {name} configurations, "
                f"but target={target}."
            )

        if any(c <= 0 for c in coefficients):
            raise ValueError(
                f"Non-positive coefficient encountered for {name}."
            )

        total = sum(coefficients)
        tolerance = 1e-10

        if target < -tolerance or target > total + tolerance:
            raise ValueError(
                f"The {name} constraint is infeasible: "
                f"target={target:.12g}, "
                f"achievable range=[0, {total:.12g}]."
            )

        if target <= tolerance:
            return [0.0] * len(coefficients)

        if total - target <= tolerance:
            return [1.0] * len(coefficients)

        def get_values(lam):
            return [
                min(1.0, max(0.0, 0.5 - lam * c))
                for c in coefficients
            ]

        def constraint_value(lam):
            values = get_values(lam)

            return sum(
                c * x for c, x in zip(coefficients, values)
            )

        lo = -1.0
        hi = 1.0

        while constraint_value(lo) < target:
            lo *= 2.0

        while constraint_value(hi) > target:
            hi *= 2.0

        for _ in range(200):
            mid = (lo + hi) / 2.0
            value = constraint_value(mid)

            if abs(value - target) < 1e-13:
                break

            if value > target:
                lo = mid
            else:
                hi = mid

        return get_values((lo + hi) / 2.0)

    # =========================================================
    # Forward mechanism
    # =========================================================

    def forward(self, x):
        """
        Apply the mechanism.

        Args:
            x:
                Shape (2*n,) or (batch_size, 2*n).

        Returns:
            Selection probabilities:
                Shape (n,) or (batch_size, n).
        """

        if x.shape[-1] != 2 * self.n:
            raise ValueError(
                f"Expected last dimension {2 * self.n}, "
                f"received {x.shape[-1]}."
            )

        if not torch.all((x == 0) | (x == 1)):
            raise ValueError("Reports must be binary (0 or 1).")

        was_unbatched = x.ndim == 1

        if was_unbatched:
            x = x.unsqueeze(0)

        outputs = []

        for row in x.detach().cpu().tolist():

            self_reports = [
                int(v) for v in row[:self.n]
            ]

            referee_reports = [
                int(v) for v in row[self.n:]
            ]

            probabilities = [0.0] * self.n

            # -------------------------------------------------
            # Determine M: agents with maximal referee report.
            # -------------------------------------------------

            if any(referee_reports):
                M = [
                    i for i in range(self.n)
                    if referee_reports[i] == 1
                ]

                maximal_referee_is_high = True

            else:
                M = list(range(self.n))
                maximal_referee_is_high = False

            # -------------------------------------------------
            # Divide M according to self-reports.
            # -------------------------------------------------

            M0 = [
                i for i in M
                if self_reports[i] == 0
            ]

            M1 = [
                i for i in M
                if self_reports[i] == 1
            ]

            # -------------------------------------------------
            # Case 1: all agents in M have identical
            # self-reports. Choose uniformly from M.
            # -------------------------------------------------

            if not M0 or not M1:

                for i in M:
                    probabilities[i] = 1.0 / len(M)

            # -------------------------------------------------
            # Case 2: mixed self-reports.
            # -------------------------------------------------

            else:

                if self.low_precision:

                    # -----------------------------------------
                    # r < r_star
                    # -----------------------------------------

                    if maximal_referee_is_high:

                        # Calculate the four-partition z.
                        z = (
                            sum(
                                self_reports[i] == 0
                                and referee_reports[i] == 0
                                for i in range(self.n)
                            ),
                            sum(
                                self_reports[i] == 0
                                and referee_reports[i] == 1
                                for i in range(self.n)
                            ),
                            sum(
                                self_reports[i] == 1
                                and referee_reports[i] == 0
                                for i in range(self.n)
                            ),
                            sum(
                                self_reports[i] == 1
                                and referee_reports[i] == 1
                                for i in range(self.n)
                            )
                        )

                        alpha = self.alpha_values[
                            self.alpha_index[z]
                        ].item()

                        for i in M0:
                            probabilities[i] = (
                                alpha / len(M0)
                            )

                        for i in M1:
                            probabilities[i] = (
                                (1.0 - alpha) / len(M1)
                            )

                    else:

                        # All referee reports are low:
                        # choose uniformly from M0.

                        for i in M0:
                            probabilities[i] = 1.0 / len(M0)

                else:

                    # -----------------------------------------
                    # r >= r_star
                    # -----------------------------------------

                    if maximal_referee_is_high:

                        # Choose uniformly from M1.

                        for i in M1:
                            probabilities[i] = 1.0 / len(M1)

                    else:

                        # All referee reports are low.
                        # Calculate the two-partition z.

                        z = (
                            sum(v == 0 for v in self_reports),
                            sum(v == 1 for v in self_reports)
                        )

                        beta = self.beta_values[
                            self.beta_index[z]
                        ].item()

                        for i in M0:
                            probabilities[i] = (
                                beta / len(M0)
                            )

                        for i in M1:
                            probabilities[i] = (
                                (1.0 - beta) / len(M1)
                            )

            outputs.append(probabilities)

        result = torch.tensor(
            outputs,
            dtype=torch.float64,
            device=x.device
        )

        if was_unbatched:
            return result.squeeze(0)

        return result
