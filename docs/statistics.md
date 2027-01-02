# Statistical methodology

This page states and proves the properties of the two statistical procedures used in this repository, the promotion test and the sequential monitor. Both are tests by betting. A nonnegative wealth process starts at one and has expectation at most one under the null hypothesis, so a large value is evidence against the hypothesis, with an error probability that is controlled by Markov's inequality. The implementation is in `src/potato_leaf/bets.py` and `src/potato_leaf/novelty.py`, and `tests/test_bets.py` and `tests/test_models.py` verify the statements numerically. The constructions are taken from the literature cited at the end. For each guarantee, the assumptions are stated together with the extent to which they are satisfied in this project.

## Test for the mean of bounded observations

Let $`x_1, \dots, x_n`$ be independent random variables in $`[-1, 1]`$ with expectations $`\mu_1, \dots, \mu_n`$. For leaf $`i`$, $`x_i`$ is the proportion of its photographs classified correctly by the candidate minus the same proportion for the served model. Every leaf of PlantVillage in this project has exactly four photographs, so the mean over the leaves equals the mean over the photographs. For groups of unequal size the two differ, and the external criteria use the test for sums over groups of Section 6 in the [theoretical framework](research/theory.md). The null hypothesis states that the mean loss of the candidate is at least the margin $`m`$,

```math
H_0:\quad \bar\mu = \frac{1}{n} \sum_{i=1}^{n} \mu_i \le -m, \qquad -1 < m < 1.
```

For a betting fraction $`b \in (0, 1)`$ define $`\lambda = b / (1 - m)`$ and the terminal wealth

```math
W_b = \prod_{i=1}^{n} \bigl( 1 + \lambda \, (x_i + m) \bigr).
```

Every factor is positive, because $`x_i + m \ge -(1 - m)`$ implies $`1 + \lambda (x_i + m) \ge 1 - b > 0`$. By independence and the inequality $`1 + t \le e^t`$,

```math
\mathbb{E}\, W_b = \prod_{i=1}^{n} \bigl( 1 + \lambda (\mu_i + m) \bigr) \le \exp\Bigl( \lambda \, n \, (\bar\mu + m) \Bigr) \le 1 \quad \text{under } H_0 .
```

The mixture $`W = \frac{1}{3}(W_{0.25} + W_{0.5} + W_{0.95})`$ over fractions that are fixed in advance also has expectation at most one and retains power over a range of effect sizes. Markov's inequality yields the test

```math
\mathbb{P}_{H_0} \bigl( W \ge 1/\alpha \bigr) \le \alpha \qquad \text{for every } n .
```

The result does not rely on a normal approximation and does not require identically distributed leaves. The test is conservative. In the simulation reported in `results/release.json`, the rejection rate at the boundary of the null hypothesis is far below the nominal level.

The assumption of independence cannot be omitted. Suppose that $`x_1 = \dots = x_n = 1`$ with probability $`(1 - m)/2`$ and $`x_1 = \dots = x_n = -1`$ otherwise. Each $`x_i`$ then has expectation $`-m`$, so the null hypothesis holds, whereas the wealth diverges with $`n`$ on the first event. The error probability of the test approaches $`(1 - m)/2`$.

## Dependence induced by cross-validation

If the leaves are sampled independently and scored by a fixed model that was not trained on any of them, the observations are independent and the guarantee applies to that model. The function `release.decide` can be applied to such scores when new photographs are available. The registry of this repository accepts only evidence on the leaves of its manifest.

The evidence in this repository is obtained by cross-validation. Each leaf is scored by models that were trained on most of the other leaves. The scores of different leaves are therefore dependent, the guarantee does not apply directly, and the evidence refers to the training recipe instead of a single fitted model.

The effect of this dependence was estimated by simulation. New data sets of 538 leaves were drawn from a normal model with the class means of the embeddings, their covariance between leaves and their covariance between photographs of the same leaf. On each data set, two linear classifiers were trained and evaluated with the complete protocol of five repetitions of five-fold cross-validation. One of them received only the leading components and was therefore less accurate. Its mean loss over all data sets was used as the margin $`m`$, so every acceptance is an error.

| Criterion | Margin (percentage points) | Accepted at nominal level 5% | Upper 95% confidence bound |
|---|---|---|---|
| Accuracy | 3.0 | 0.8% of 500 | 1.8% |
| Recall, healthy | 16.0 | 0.0% of 500 | 0.6% |

The estimated error rates are below the nominal level. The standard deviation of the mean difference was 1.09 and 0.78 times the value expected for independent leaves, which indicates weak dependence. This is an empirical result for linear classifiers and normally distributed embeddings and does not constitute a general guarantee.

## Finite-sample limitations of minority-class inference

Suppose that the candidate and the served model agree on all $`n`$ leaves of a class. This event has probability $`(1 - m)^n`$ for a candidate that fails completely on a proportion $`m`$ of the leaves and agrees with the served model on the others. Any valid test at level $`\alpha`$ can therefore establish non-inferiority only for margins that satisfy

```math
m \ge 1 - \alpha^{1/n}, \qquad \text{which is } 7.6 \text{ percentage points for } n = 38,\ \alpha = 0.05 .
```

The test defined above attains this bound in the limit $`b \to 1`$, where its wealth equals $`(1 - m)^{-n}`$. PlantVillage contains 38 healthy potato leaves, so no procedure can establish a loss of less than 7.6 percentage points in their recall with these data. A second proposal requires an e-value of 120, as derived in the section on repeated proposals, and the corresponding bound is 11.8 percentage points. The margin in `params.yaml` is therefore 15 percentage points for this class. A smaller margin requires additional healthy leaves.

## Multiple criteria

A candidate is promoted only if every criterion is satisfied. If the candidate violates at least one criterion, promotion requires a false rejection for that criterion, which has probability at most $`\alpha`$. The probability of promoting a candidate that violates any criterion is therefore at most $`\alpha`$, regardless of the number of criteria, and no correction for multiplicity is required. This is the intersection-union argument of Berger (1982).

## Repeated proposals

Repeated proposals on the same leaves increase the probability of an erroneous promotion. The registry counts the proposals that use the same leaves and the same protocol. The $`k`$-th candidate is compared with the model that is served at this time. This model was selected by the earlier decisions on the same leaves, so it is random, and it can be any of the $`k - 1`$ earlier candidates. The bound has to hold for each of these comparisons at once. The registry therefore tests the $`k`$-th proposal at the level

```math
\alpha_k = \frac{\alpha}{k (k + 1) \max(1, k - 1)}, \qquad \sum_{k=1}^{\infty} \max(1, k - 1)\, \alpha_k = \alpha \sum_{k=1}^{\infty} \Bigl( \frac{1}{k} - \frac{1}{k + 1} \Bigr) = \alpha .
```

The required e-values are 40, then 120, then 480. If a candidate violates a criterion of minimum performance, which needs no comparison, it is promoted with probability at most $`\alpha_k`$. Otherwise it can be inferior to some of the $`k - 1`$ models that could be served, and the probability that it is promoted in place of one of them is at most $`(k - 1)\, \alpha_k`$. The sum over all proposals is at most $`\alpha`$, regardless of their number.

This argument requires that the candidates are selected without reference to their scores on these leaves. A recipe that was modified after an analysis of the errors on these leaves has used them for training, and only new leaves can then provide valid evidence. The recipes compared in this repository were all evaluated before the rules were applied, and the margins were chosen with knowledge of these results. The decisions among these recipes therefore illustrate the procedure and are not confirmatory. With 38 healthy leaves, the e-value for a candidate that agrees with the served model on all of them is 130. A third proposal requires 480 and can be accepted only if the recall of healthy leaves improves by at least 3.8 percentage points.

The registry cannot verify for the leaves of PlantVillage that a candidate was chosen without reference to its scores, because these leaves are also the training data of every candidate. A release for the laboratory is therefore a decision of model development with a controlled procedure, and not a confirmatory statement. For the field, where the photographs of the test partition are used for nothing else, the registry enforces the condition. It evaluates only candidates that were declared, in a fixed order and with a fixed served model, before the first evaluation, and it refuses test photographs that were examined earlier. Section 11 of the [theoretical framework](research/theory.md) states the resulting guarantee for the complete life of a model, and the conditions under which it holds without an assumption on the p-values of the monitor.

## Conformal p-values for individual images

The training leaves are divided at random into two halves. The nonconformity score $`s`$ of an image is one minus its mean cosine similarity to the five nearest leaves of the first half. One photograph of each of the $`n`$ leaves of the second half is scored in the same way. Conditionally on the first half, these scores $`S_1, \dots, S_n`$ and the score of an image of a new leaf from the same distribution are independent and identically distributed. With $`r`$ the number of indices $`i`$ for which $`S_i \ge s`$, the conformal p-value

```math
p = \frac{r + 1}{n + 1}
```

satisfies $`\mathbb{P}(p \le a) \le a`$ for every $`a \in [0, 1]`$, where the probability refers jointly to the calibration leaves and the new image. The service rejects an image at the level $`a = 0.01`$.

A sequential monitor uses the same calibration scores for every image. If these scores are small by chance, all p-values are too small, and marginal validity is insufficient. Let $`U(s) = \mathbb{P}(S \ge s)`$ denote the probability that an image from the training distribution has a score of at least $`s`$. This quantity is a valid p-value for every image but is unknown. The variables $`V_i = \mathbb{P}(S > S_i)`$ are uniformly distributed, or stochastically smaller when scores are tied. Let $`b_1 \le \dots \le b_n`$ satisfy

```math
\mathbb{P} \bigl( U_{(i)} \le b_i \ \text{for all } i \bigr) = 0.95
```

for the order statistics of $`n`$ independent uniform variables. The ordered values $`V_{(i)}`$ then satisfy the same bounds with probability at least 0.95. If $`r < n`$ calibration scores are at least $`s`$, the next smaller calibration score is below $`s`$ and corresponds to $`V_{(r+1)}`$, so $`U(s) \le V_{(r+1)} \le b_{r+1}`$. The value $`\hat p = b_{r+1}`$, or 1 if $`r = n`$, is therefore at least $`U(s)`$ simultaneously for all future images, with probability at least 0.95 over the calibration leaves. This is a calibration-conditional guarantee in the sense of Bates and co-authors (2023).

The probability above is computed exactly. The order statistics of uniform variables are distributed as the jump times of a Poisson process conditioned on $`n`$ jumps before time 1, and a recursion over $`b_1, \dots, b_n`$ propagates the distribution of the number of jumps. Each $`b_i`$ is the same quantile of its order statistic, and bisection determines the quantile for which the probability equals 0.95. For the 269 calibration leaves the smallest value is $`b_1 = 0.023`$, against $`p = 0.004`$. The difference is the cost of the conditional guarantee.

## Sequential monitoring

The sequential detector tests for an increased rate of out-of-distribution observations. It uses the values $`p_t = \hat p`$ defined above, one for each image. The densities $`f_k(p) = k \, p^{k-1}`$ with $`k = 0.5`$ and $`k = 0.8`$ integrate to one and are decreasing, so $`\mathbb{E} f_k(p_t) \le 1`$ for every valid p-value $`p_t`$. The detector computes

```math
M_t = \max(M_{t-1}, 1) \, f_k(p_t), \qquad M_0 = 1,
```

and raises an alarm when the average over the two values of $`k`$ reaches $`c = 10\,000`$. Let $`R_t = (R_{t-1} + 1) f_k(p_t)`$ with $`R_0 = 0`$. By induction, $`M_t \le R_t`$ for $`t \ge 1`$, since $`\max(M_{t-1}, 1) \le R_{t-1} + 1`$. If the p-values are valid and independent conditionally on the calibration leaves, $`R_t - t`$ is a supermartingale that starts at zero, and the time $`\tau`$ of the first alarm satisfies

```math
c \le \mathbb{E}\, R_\tau \le \mathbb{E}\, \tau .
```

The expected number of images before a false alarm is therefore at least 10,000, although the statistic is evaluated after every image. This construction is the e-detector of Shin, Ramdas and Rinaldo (2024). Repeated tests on fixed windows do not have this property, because their error probabilities accumulate.

The guarantee holds for the served model with probability at least 0.95 over the calibration leaves. No alarm occurred in 25 folds with 40 streams of 20,000 unchanged images each.

The same inequality bounds the probability of an early false alarm. For a fixed number $`n`$ of images, optional stopping at the smaller of $`\tau`$ and $`n`$ gives $`c \, \mathbb P(\tau \le n) \le n`$, so a false alarm within 1,000 images has probability at most 10%.

The result requires that the images depict different leaves that are sampled independently from the training distribution as long as no change occurs. Repeated images of one atypical leaf enter the statistic separately although they constitute one observation. If photographs that belong together arrive within a known time, the command `python -m potato_leaf.monitor --pause SECONDS` treats them as one step with the mean of their factors. The guarantee then holds for the number of such batches, with any dependence within a batch (Proposition 14 of the [theoretical framework](research/theory.md)).

## Several replicas, restarts and correlated traffic

A deployment distributes its images over several replicas, and each replica monitors only the images that it receives. The following statement separates the guarantee of one replica from the one of the complete system.

**Proposition** (derived). *Let $`N`$ replicas run the detector, and let each image be assigned to a replica without reference to its content. Let the p-value of every image be valid conditionally on all previous images and assignments. Let replicas be restarted at times that depend only on the past, with an initial state after each restart. Let $`T`$ be the total number of images in the system until the first alarm of any replica. Then $`\mathbb E\, T \ge c`$, and $`\mathbb P(T \le n) \le n/c`$.*

*Proof.* Let $`R^i_t`$ be the process $`R`$ of replica $`i`$ after $`t`$ images of the system, and let $`S_t = \sum_i R^i_t`$. Image $`t`$ changes only the process of the replica that receives it, whose conditional expectation is at most $`R^i_{t-1} + 1`$. A restart sets one process to zero and cannot increase the sum. Hence $`S_t - t`$ is a supermartingale that starts at zero. At the first alarm some $`R^i_t`$ is at least $`c`$, so $`S_t \ge c`$, and the argument of the previous section applies to $`S_t`$. $`\blacksquare`$

The bound of 10,000 images between false alarms therefore holds for the traffic of the complete system and does not deteriorate with the number of replicas. What deteriorates is the detection. After a change, each replica accumulates evidence only from its own images, so the delay in images of the system grows in proportion to the number of replicas, and a restart discards the evidence that was collected before. A single detector for the system is obtained from the combined logs, since every record begins with its time: `sort` merges the log files, and `python -m potato_leaf.monitor` applies the detector to the result.

The condition on the p-values excludes correlated traffic. If one user uploads ten photographs of the same unusual plant, the ten p-values are small together, the conditional expectation exceeds one, and neither statement holds. A load balancer that sends all images of one user to one replica concentrates this effect. An alarm under such traffic is evidence that the images are not independent draws from the training distribution, and it does not distinguish a lasting change from a repeated object. The operator has to inspect the images before an alarm is interpreted as a change of the population.

## Summary of guarantees and assumptions

| Guarantee | Assumptions | Status in this repository |
|---|---|---|
| Probability at most 5% of ever promoting an inferior candidate | independent leaves, scores of fixed models, candidates selected without reference to these scores | scores are obtained by cross-validation; the error rate was estimated by simulation; the selection of the candidates is not verified |
| Probability at most 1% of rejecting an image from the training distribution | new leaf from the training distribution | marginal over the calibration leaves; the observed rate under cross-validation is 0.6% |
| Probability at most 5% of ever releasing a model for the field that violates an external criterion | independent acquisition groups, which need not be identically distributed or of equal size; candidates declared before the evaluation on photographs that were not examined earlier | the registry enforces the declaration; independence is an assumption; the result refers to the days and the region of the test partition and to its reference labels |
| Probability at most 5% of ever accepting published labels of which at most 80% can be confirmed by the panel, in any class of any collection | random draw after the manifest is fixed; answers of the experts that do not depend on the sample | the registry draws the sample; no expert has answered yet |
| Probability at most 20% of an unjustified release for the field or a false alarm within 1,000 images after one release | the conditions of the previous release guarantee; images after the release from the population of the calibration leaves | no release for the field exists; for the served model the bound for a false alarm is 15% |
| Expected number of images in the complete system before a false alarm at least 10,000 | independent images of different leaves from the training distribution, assigned to the replicas without reference to their content | holds for the served model with 95% confidence; does not hold for repeated images of one plant |
| Probability at most 1% of reporting an accuracy below 95% in error | labelled images are a random sample of independent images that received a diagnosis | depends on the selection of labelled images; the report states their number |

## References

S. Bates, E. Candès, L. Lei, Y. Romano and M. Sesia, Testing for outliers with conformal p-values, *The Annals of Statistics* 51, 2023. R. L. Berger, Multiparameter hypothesis testing and acceptance sampling, *Technometrics* 24, 1982. J. Shin, A. Ramdas and A. Rinaldo, E-detectors: a nonparametric framework for sequential change detection, *The New England Journal of Statistics in Data Science* 2, 2024. I. Waudby-Smith and A. Ramdas, Estimating means of bounded random variables by betting, *Journal of the Royal Statistical Society: Series B* 86, 2024. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005.
