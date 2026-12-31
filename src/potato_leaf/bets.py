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


def e_value(differences, margin=0.0):
    """Evidence that the mean of independent values in [-1, 1] is above -margin."""
    x = np.asarray(differences, dtype=float)
    if x.ndim != 1 or not len(x) or not np.all(np.abs(x) <= 1):
        raise ValueError("Expected a list of numbers between -1 and 1.")
    if not -1 < margin < 1:
        raise ValueError("The margin must lie between -1 and 1.")
    money = [np.log1p(bet / (1 - margin) * (x + margin)).sum() for bet in BETS]
    return float(np.exp(np.minimum(money, 700)).mean())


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
        p = np.broadcast_to(np.asarray(p, dtype=float), self.money.shape[1:])
        if not np.all((p > 0) & (p <= 1)):
            raise ValueError("A p-value must be above 0 and at most 1.")
        powers = np.array(POWERS)[:, None]
        self.money = np.maximum(self.money, 1) * powers * p ** (powers - 1)
        alarm = self.level >= 1
        self.money[:, alarm] = 1
        return alarm

    @property
    def level(self):
        """Evidence of a change in each stream, as a share of what raises the alarm."""
        return self.money.mean(axis=0) / self.mean_run
