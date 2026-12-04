"""
In this file there are functions that output the utility some models
from literature achieve with different p, r, n
"""


def dsic_utility(n, p, q, r):
    return r - (2*r - 1)/(2**n)


def bic_self_report_utility(n, p, q, r):
    Q = p * r + (1 - p) * (1 - r)
    utility = (
        r - (2 * r - 1) / (2 ** n) * (
            1 - (
                r * (1 - r) * ((2 * p - 1) ** 2) / Q / (1 - Q) * (
                    min(1 - (1-Q) ** (n-1), ((2**n) * (1 - Q) - (2 - Q) ** n + Q)/Q)
                )
            )
        )
    )
    return utility


def bic_other_report_utility(n, p, q, r):
    Q = q * r + (1 - q) * (1 - r)
    utility = (
        r - (2 * r - 1) / (2**n) * (
            1 - (
                r * (1 - r) * ((2 * q - 1) ** 2) * (1 - Q ** (n - 1)) / Q / (1 - Q)
            )
        )
    )
    return utility


def epic_3_own_report_utility(n, p, q, r):
    Q = p * r + (1 - p) * (1 - r)
    utility = (
        r - (2 * r - 1)/8 * (
            1 - (
                r * (1 - r) * ((2 * p - 1) ** 2) / Q * min(2, (Q/(1-Q)) ** 2)
            )
        )
    )
    return utility


if __name__ == '__main__':
    print(bic_other_report_utility(3, 0.9, 0.8, 0.8))
    print(dsic_utility(3, 0.9, 0.8, 0.7))

