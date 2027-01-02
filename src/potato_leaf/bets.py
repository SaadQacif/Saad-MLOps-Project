r"""Tests by betting, used to release models and to watch the service.

A test starts with one unit of money and bets against a hypothesis at prices that are fair when the
hypothesis holds. The money left at the end is an e-value: its expected value is at most one if the
hypothesis is true, so by Markov's inequality it reaches 1 / alpha with probability at most alpha.
This holds for every sample size, which matters with 38 healthy leaves. docs/statistics.md has the
proofs.
"""

import numpy as np

BETS = (0.25, 0.5, 0.95)  # shares of the money at risk, fixed in advance and averaged
POWERS = (0.5, 0.8)  # bets on small p-values, fixed in advance and averaged


def evidence_of_gain(gains, loss, shared=1):
    """Evidence that the expectations of independent gains have a positive sum. No gain may lie below -`loss`.

    The gains need neither the same distribution nor a common expectation. With the share b of the money at risk,
    each factor 1 + b / loss * gain is at least 1 - b, and the expected product is at most one if the sum is not
    positive. If up to `shared` gains can depend on each other in any way, such as groups of photographs of one plant,
    the root of the product of this order has the same property.
    """
    x = np.asarray(gains, dtype=float)
    if x.ndim != 1 or not len(x) or not np.isfinite(x).all() or loss <= 0 or x.min() < -loss * (1 + 1e-12):
        raise ValueError("Expected a list of numbers that are not below the largest loss.")
    if shared < 1:
        raise ValueError("At least one gain depends on itself.")
    money = [np.log1p(bet / loss * x).sum() / shared for bet in BETS]
    return float(np.exp(np.minimum(money, 700)).mean())


def e_value(differences, margin=0.0):
    """Evidence that the mean of independent values in [-1, 1] is above -margin."""
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or not len(x) or not np.all(np.abs(x) <= 1):
        raise ValueError("Expected a list of numbers between -1 and 1.")
    if not -1 < margin < 1:
        raise ValueError("The margin must lie between -1 and 1.")
    return evidence_of_gain(x + margin, 1 - margin)


class Watch:
    """Follows a stream of p-values and raises an alarm when they become too small.

    Each bet is a running product that restarts from one whenever it falls below one. While the
    p-values are valid, at least `mean_run` of them pass on average before a false alarm.
    """

    def __init__(self, mean_run, streams=1):
        self.mean_run = mean_run
        self.money = np.ones((len(POWERS), streams))

    def add(self, p):
        """Take the next p-value of each stream. True means alarm, after which that stream starts afresh."""
        return self.multiply(np.broadcast_to(np.asarray(p, dtype=float), self.money.shape[1:]))

    def add_batch(self, p):
        """Take the p-values of photographs that arrived together, as one step of a single stream.

        The photographs of a batch can depend on each other in any way, for example if they show the same plant. Each
        batch then counts as one in `mean_run`.
        """
        return self.multiply(np.asarray(p, dtype=float), together=True)

    def multiply(self, p, together=False):
        if not (p.size and np.all((p > 0) & (p <= 1))):
            raise ValueError("A p-value must be above 0 and at most 1.")
        powers = np.array(POWERS)[:, None]
        factors = powers * p ** (powers - 1)
        self.money = np.maximum(self.money, 1) * (factors.mean(axis=1, keepdims=True) if together else factors)
        alarm = self.level >= 1
        self.money[:, alarm] = 1
        return alarm

    @property
    def level(self):
        """Evidence of a change in each stream, as a share of what raises the alarm."""
        return self.money.mean(axis=0) / self.mean_run
