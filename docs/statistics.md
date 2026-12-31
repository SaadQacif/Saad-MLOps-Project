# The two tests

A new model is released, and a change in the photographs is reported, by the same idea. A test starts with one unit of money and bets against a hypothesis at odds that are fair if the hypothesis is true. If the money grows large, either the hypothesis is false or something improbable happened, and the probability is known. The code is in `src/potato_leaf/bets.py`, about fifty lines, and the familiarity check is in `src/potato_leaf/novelty.py`. `tests/test_bets.py` and `tests/test_models.py` check the statements below. Each guarantee has conditions, and this page says for each of them whether it is met here, or what was measured where it is not.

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

No approximation by a normal distribution is involved, and the leaves need not have equal expectations. The price is power: in the simulation of `results/release.json` a check at the limit passes in far fewer runs than it may.

The independence of the leaves is essential. Suppose that one coin decides for all leaves together, $`x_1 = \dots = x_n = 1`$ with probability $`(1 - m)/2`$ and $`-1`$ otherwise. The mean of each $`x_i`$ is $`-m`$, so the model is one that must not pass, and yet the money grows without limit whenever the coin shows one side. The test then errs almost half of the time.

## Leaves in cross-validation

Leaves that were drawn on their own from one source, and scored by a finished model that has learned from none of them, are independent. The theorem then holds as it stands, for that model. With new photographs at hand, `release.decide` can be applied to such scores. The registry of this repository accepts only evidence on the leaves of its manifest.

The evidence in this repository is of another kind. Each leaf is scored by models that have learned from most of the other leaves. The scores of two leaves therefore depend on each other through the training, the theorem does not cover them, and the evidence speaks about the training recipe and not about one finished model.

The size of the effect was measured. A distribution with the class means of the embeddings, the covariance between leaves and the covariance between the photographs of a leaf yields as many new data sets of 538 leaves as one likes. On each data set two linear classifiers were trained and scored with the protocol of the evaluation, five repetitions of five folds. One of them saw only the first few components and was therefore weaker. Its mean loss over all data sets was taken as the forbidden loss $`m`$, so that every pass is an error.

| Check | Forbidden loss (points) | Passed at level 5% | At most, with 95% confidence |
|---|---|---|---|
| Accuracy | 3.0 | 1.0% of 500 | 2.1% |
| Recall of healthy leaves | 16.0 | 0.0% of 500 | 0.6% |

The errors stay below the level that the theorem would allow for independent leaves. The spread of the mean difference was 1.09 and 0.78 times what independent leaves would give, so the dependence is small on data like these. This is a measurement. It is no proof, and it covers linear classifiers on normally distributed embeddings.

## What 38 leaves can show

Suppose that the new model neither gains nor loses on any of $`n`$ leaves. This also happens with probability $`(1 - m)^n`$ for a model that fails completely on a share $`m`$ of all leaves and equals the served one on the rest. A valid test may call the new model harmless only if that probability is at most $`\alpha`$, so whatever the test, it can rule out only losses of

```math
m \ge 1 - \alpha^{1/n}, \qquad \text{which is } 7.6 \text{ points for } n = 38,\ \alpha = 0.05 .
```

The test above reaches the same limit as $`b \to 1`$, because its money is then $`(1 - m)^{-n}`$. There are 38 healthy leaves in PlantVillage, so nobody can show with them that less than 7.6 points of their recall are lost. A second proposal on the same leaves, for which the section on several proposals asks evidence of 120, could not be passed below 11.8 points even by a flawless model. The limit in `params.yaml` is 15 points for this reason, and more photographs of healthy leaves would be the way to tighten it.

## Several checks at once

A model is released only when every check passes. Suppose one rule is broken. The release then requires that the check of that very rule passes, which has probability at most $`\alpha`$. The probability of releasing a model that breaks at least one rule is therefore at most $`\alpha`$ whatever the number of checks, and no correction for their number is needed. This is the intersection-union argument of Berger (1982).

## Several proposals

A bad model has a chance of at most $`\alpha`$ to pass once. Whoever proposes one model after another on the same leaves gets a new chance each time. The registry counts the proposals made with the same leaves and the same protocol and tests the $`k`$-th one at the level

```math
\alpha_k = \frac{\alpha}{k (k + 1)}, \qquad \sum_{k=1}^{\infty} \alpha_k = \alpha \sum_{k=1}^{\infty} \Bigl( \frac{1}{k} - \frac{1}{k + 1} \Bigr) = \alpha ,
```

so it asks for evidence of 40, then 120, then 240. The probability that any harmful model is ever released on these leaves is then at most $`\alpha`$, however many are proposed.

This needs proposals that were chosen without a look at the scores of these leaves. Whoever studies the mistakes on them, changes the recipe and proposes again has used the leaves for training. No level makes up for that, and only new leaves do. The recipes compared in this repository were all measured before any rule was applied to them, and the limits were set with these results in view, so the decisions among them illustrate the rules. With 38 healthy leaves a third proposal cannot pass unless it also gains on them, since $`(1 - 0.15)^{-38}`$ is about 480 and the average of the three bets reaches 130, which is below 240.

## A p-value for a photograph

The training leaves are split at random into two halves. The score $`s`$ of a photograph is one minus its mean cosine similarity to the five nearest leaves of the first half. One photograph of each of the $`n`$ leaves in the second half is scored in the same way. Given the first half, these scores $`S_1, \dots, S_n`$ and the score of a photograph of a new leaf from the same source are independent draws from one distribution. With $`r`$ the number of the $`S_i`$ that are at least $`s`$, the p-value

```math
p = \frac{r + 1}{n + 1}
```

is at most $`a`$ with probability at most $`a`$. The probability is taken over the leaves and the photograph together. It marks a photograph as unfamiliar at $`a = 0.01`$.

A monitor uses the same $`S_i`$ for every photograph. If they happen to be small, all p-values are too small, and a statement on average over the $`S_i`$ is no help. Let $`U(s) = \mathbb{P}(S \ge s)`$ be the true share of familiar photographs that score at least $`s`$. It is a valid p-value for every photograph, and it is unknown. The values $`V_i = \mathbb{P}(S > S_i)`$ are uniform, or smaller where scores tie. Let $`b_1 \le \dots \le b_n`$ be numbers with

```math
\mathbb{P} \bigl( U_{(i)} \le b_i \ \text{for all } i \bigr) = 0.95
```

for the ordered values of $`n`$ uniform numbers. The $`V_i`$ in ascending order therefore stay below the same bounds with probability at least 0.95. When $`r`$ of the scores are at least $`s`$ and $`r < n`$, the next lower one lies below $`s`$ and has the value $`V_{(r+1)}`$, so $`U(s) \le V_{(r+1)} \le b_{r+1}`$. The number $`\hat p = b_{r+1}`$, or 1 when $`r = n`$, is therefore at least $`U(s)`$ for all photographs that will ever come, with probability 0.95 over the choice of the leaves. This is a calibration-conditional guarantee in the sense of Bates and co-authors (2023).

The probability above is computed exactly. The ordered uniform numbers are the jumps of a Poisson process that is known to have $`n`$ jumps by time 1, and a recursion over $`b_1, \dots, b_n`$ follows the distribution of its count. Each $`b_i`$ is the same quantile of its own order statistic, and a bisection finds the quantile that gives 0.95. For the 269 leaves of the second half the smallest value is $`b_1 = 0.023`$, against $`p = 0.004`$. The monitor pays for its guarantee with this factor.

## A test that never stops

The monitor bets on the numbers $`p_t = \hat p`$ of the last section, one for each photograph. The densities $`f_k(p) = k \, p^{k-1}`$ with $`k = 0.5`$ and $`k = 0.8`$ integrate to one and decrease, so $`\mathbb{E} f_k(p_t) \le 1`$ whenever $`p_t`$ is valid. The monitor follows

```math
M_t = \max(M_{t-1}, 1) \, f_k(p_t), \qquad M_0 = 1,
```

and raises an alarm when the average over the two values of $`k`$ reaches $`c = 10\,000`$. Let $`R_t = (R_{t-1} + 1) f_k(p_t)`$ with $`R_0 = 0`$. By induction $`M_t \le R_t`$ for $`t \ge 1`$, since $`\max(M_{t-1}, 1) \le R_{t-1} + 1`$. While the p-values are valid and independent given the training leaves, $`R_t - t`$ is a supermartingale that starts at zero, so for the time $`\tau`$ of the first alarm

```math
c \le \mathbb{E}\, R_\tau \le \mathbb{E}\, \tau .
```

On average at least 10,000 photographs pass between false alarms, although the test looks at every single one. A test on fixed windows has no such property, because its error adds up over the windows. This construction is the e-detector of Shin, Ramdas and Rinaldo (2022).

With probability 0.95 over the choice of the training leaves this holds for the model that is served, and not only on average over all models that might have been trained. In 25 folds with 40 streams of 20,000 unchanged photographs each, no alarm was raised.

It rests on one more condition. The photographs that arrive have to show different leaves, chosen independently from the same source as long as nothing changes. Ten photographs of the same unusual leaf count as ten in the bets and are one observation. Two pods that share the traffic each follow their own photographs, so the average between two false alarms holds for each of them.

## The conditions in one place

| Guarantee | Holds exactly when | In this repository |
|---|---|---|
| A harmful model is released with probability at most 5%, over all proposals | the leaves are independent and score finished models, and no proposal was chosen by its scores on them | the scores come from cross-validation; the error was measured above |
| A familiar photograph is marked with probability at most 1% | the photograph shows a new leaf from the source of the training photographs | holds on average over the training leaves; 0.6% were marked in cross-validation |
| At least 10,000 photographs pass on average between false alarms | the photographs show independent new leaves from that source | holds for the served model with 95% confidence |
| Accuracy below the promise is reported wrongly with probability at most 5% | the labelled photographs are a random sample of the independent answers | depends on who sends labels, so the report states how many answers were labelled |

## References

S. Bates, E. Candès, L. Lei, Y. Romano and M. Sesia, Testing for outliers with conformal p-values, *The Annals of Statistics* 51, 2023. R. L. Berger, Multiparameter hypothesis testing and acceptance sampling, *Technometrics* 24, 1982. J. Shin, A. Ramdas and A. Rinaldo, E-detectors: a nonparametric framework for sequential change detection, arXiv:2203.03532, 2022. I. Waudby-Smith and A. Ramdas, Estimating means of bounded random variables by betting, arXiv:2010.09686, 2020. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005.
