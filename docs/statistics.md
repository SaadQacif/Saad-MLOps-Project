# The two tests

A new model is released, and a change in the photographs is reported, by the same idea. A test starts with one unit of money and bets against a hypothesis at odds that are fair if the hypothesis is true. If the money grows large, either the hypothesis is false or something improbable happened, and the probability is known. The code is in `src/potato_leaf/bets.py`, about sixty lines, and `tests/test_bets.py` checks each statement below.

## A test for a mean

Let $`x_1, \dots, x_n`$ be independent values in $`[-1, 1]`$ with expectations $`\mu_1, \dots, \mu_n`$. For leaf $`i`$, $`x_i`$ is the share of its photographs that the new model classifies correctly minus the same share for the served model. The hypothesis is that the new model loses at least a margin $`m`$ on average,

```math
H_0:\quad \bar\mu = \frac{1}{n} \sum_{i=1}^{n} \mu_i \le -m, \qquad -1 < m < 1.
```

For a bet $`b \in (0, 1)`$ put $`\lambda = b / (1 - m)`$ and let the money after all leaves be

```math
W_b = \prod_{i=1}^{n} \bigl( 1 + \lambda \, (x_i + m) \bigr).
```

Every factor is positive, because $`x_i + m \ge -(1 - m)`$ gives $`1 + \lambda (x_i + m) \ge 1 - b > 0`$. By independence and $`1 + t \le e^t`$,

```math
\mathbb{E}\, W_b = \prod_{i=1}^{n} \bigl( 1 + \lambda (\mu_i + m) \bigr) \le \exp\Bigl( \lambda \, n \, (\bar\mu + m) \Bigr) \le 1 \quad \text{under } H_0 .
```

The average $`W = \frac{1}{3}(W_{0.25} + W_{0.5} + W_{0.95})`$ over bets that were fixed in advance also has expectation at most one, and it is large when any of the three bets does well. Markov's inequality gives the test,

```math
\mathbb{P}_{H_0} \bigl( W \ge 1/\alpha \bigr) \le \alpha \qquad \text{for every } n .
```

No approximation by a normal distribution is involved, and the leaves need not have equal expectations. The price is power: in the simulation of `results/release.json` a check wrongly passes in less than 1% of the runs, although 5% would be allowed.

## What 38 leaves can show

Suppose that the new model neither gains nor loses on any of $`n`$ leaves. This also happens with probability $`(1 - m)^n`$ for a model that fails completely on a share $`m`$ of all leaves and equals the served one on the rest. A valid test may call the new model harmless only if that probability is at most $`\alpha`$, so whatever the test, it can rule out only losses of

```math
m \ge 1 - \alpha^{1/n}, \qquad \text{which is } 7.6 \text{ points for } n = 38,\ \alpha = 0.05 .
```

The test above reaches the same limit as $`b \to 1`$, because its money is then $`(1 - m)^{-n}`$. There are 38 healthy leaves in PlantVillage, so nobody can show with them that less than 7.6 points of their recall are lost. The limit in `params.yaml` is 12 points for this reason, and more photographs of healthy leaves would be the way to tighten it.

## Several checks at once

A model is released only when every check passes. Suppose one rule is broken. The release then requires that the check of that very rule passes, which has probability at most $`\alpha`$. The probability of releasing a model that breaks at least one rule is therefore at most $`\alpha`$ whatever the number of checks, and no correction for their number is needed. This is the intersection-union argument of Berger (1982).

## A test that never stops

The service attaches to each photograph a p-value $`p_t`$ that is small when the photograph is unlike the training photographs. The densities $`f_k(p) = k \, p^{k-1}`$ with $`k = 0.5`$ and $`k = 0.8`$ integrate to one and decrease, so $`\mathbb{E} f_k(p_t) \le 1`$ whenever $`p_t`$ is valid. The monitor follows

```math
M_t = \max(M_{t-1}, 1) \, f_k(p_t), \qquad M_0 = 1,
```

and raises an alarm when the average over the two values of $`k`$ reaches $`c = 10\,000`$. Let $`R_t = (R_{t-1} + 1) f_k(p_t)`$ with $`R_0 = 0`$. By induction $`M_t \le R_t`$ for $`t \ge 1`$, since $`\max(M_{t-1}, 1) \le R_{t-1} + 1`$. While the p-values are independent and valid, $`R_t - t`$ is a supermartingale that starts at zero, so for the time $`\tau`$ of the first alarm

```math
c \le \mathbb{E}\, R_\tau \le \mathbb{E}\, \tau .
```

On average at least 10,000 photographs pass between false alarms, although the test looks at every single one. A test on fixed windows has no such property, because its error adds up over the windows. This construction is the e-detector of Shin, Ramdas and Rinaldo (2022).

## What the guarantees rest on

The leaves are treated as independent. The held-out scores of two leaves share most of their training leaves, so this holds only approximately. The guarantee of a release decision is for one proposal. Whoever proposes many models measured on the same leaves will eventually release a bad one, and needs new leaves to notice. The p-values are valid on average over sets of training leaves and not for each set. In the simulation the monitor raised 0.2 false alarms per 10,000 photographs on average over 25 folds, and 1.95 in the worst fold.

## References

R. L. Berger, Multiparameter hypothesis testing and acceptance sampling, *Technometrics* 24, 1982. J. Shin, A. Ramdas and A. Rinaldo, E-detectors: a nonparametric framework for sequential change detection, arXiv:2203.03532, 2022. I. Waudby-Smith and A. Ramdas, Estimating means of bounded random variables by betting, arXiv:2010.09686, 2020. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005.
