# Theoretical framework

This chapter defines the quantities that the study measures and states what can and cannot be concluded from them. Each statement is marked as established, with its source, or as derived for this project, with a complete proof. The derived statements are elementary consequences of known results. They are included because the experiments use them directly, and no novelty is claimed for them. Section 12 collects the open questions.

## 1. Setting

Let $`\mathcal X`$ be the space of images and $`\mathcal Y = \{1, \dots, K\}`$ the set of classes. The source distribution $`P`$ and the target distribution $`Q`$ are probability distributions on $`\mathcal X \times \mathcal Y`$. In this study $`P`$ describes PlantVillage and $`Q`$ describes photographs acquired in the field. For a classifier $`h : \mathcal X \to \mathcal Y`$ the risks are

```math
R_P(h) = P(h(X) \ne Y), \qquad R_Q(h) = Q(h(X) \ne Y).
```

Since class proportions differ between collections, the study also uses the balanced risk $`\bar R_Q(h) = \frac{1}{K} \sum_{y} Q(h(X) \ne y \mid Y = y)`$, whose complement is the balanced accuracy.

The joint distribution can change in several ways, which require different remedies. Under covariate shift, $`P(X) \ne Q(X)`$ and $`P(Y \mid X) = Q(Y \mid X)`$ (Shimodaira, 2000). Under label shift, $`P(Y) \ne Q(Y)`$ and $`P(X \mid Y) = Q(X \mid Y)`$ (Lipton, Wang and Smola, 2018). Under conditional shift, $`P(Y \mid X)`$ and $`P(X \mid Y)`$ both change. The difference between a leaf on a paper sheet and a plant in a field is not plausibly a pure covariate shift. The stages of the disease, the varieties and the criteria for assigning a label also differ, so the relation between image and label may change. The experiments therefore make no assumption of this kind.

In-distribution generalization concerns $`R_P(h)`$ for a classifier trained on a sample from $`P`$. Domain generalization concerns $`R_Q(h)`$ when nothing from $`Q`$ is available during training. Unsupervised domain adaptation permits unlabelled images from $`Q`$. Detection of out-of-distribution inputs is the test of the hypothesis that an image follows $`P(X)`$ and makes no statement about $`R_Q(h)`$. Selective classification permits the classifier to abstain and is evaluated by its risk and its coverage together.

The balanced accuracy is invariant under label shift. It depends on $`Q`$ only through $`Q(X \mid Y)`$, so two collections with identical class-conditional distributions and different class proportions yield the same value. This is the reason for its use as the primary metric.

## 2. Empirical risk minimization with dependent observations

Let $`\mathcal H`$ be a class of classifiers and $`\hat h`$ the minimizer of the empirical risk on a sample from $`P`$. For $`n`$ independent observations and a class of finite capacity, $`R_P(\hat h) - \inf_{h \in \mathcal H} R_P(h)`$ is of order $`\sqrt{\mathrm{cap}(\mathcal H) / n}`$ with high probability, where the capacity is the Vapnik-Chervonenkis dimension for $`K = 2`$ (Vapnik, 1998). This is an established result.

The photographs of one leaf are not independent. If the leaves are independent and each contributes the average loss over its photographs, which lies in $`[0, 1]`$, the same argument applies with $`n`$ equal to the number of leaves. For PlantVillage this is 538 instead of 2,152. For the field collections the number of independent units is the number of acquisition groups, which is estimated in the [audit](audit.md).

## 3. Risk on the target domain

For two classifiers let $`\varepsilon_P(h, h') = P(h(X) \ne h'(X))`$, and define $`\varepsilon_Q`$ in the same way. The discrepancy of the domains with respect to $`\mathcal H`$ is

```math
d(P, Q) = \sup_{h, h' \in \mathcal H} \bigl| \varepsilon_P(h, h') - \varepsilon_Q(h, h') \bigr| ,
```

which is one half of the divergence $`d_{\mathcal H \Delta \mathcal H}`$ of Ben-David and co-authors (2010).

**Theorem 1** (Ben-David et al., 2010, established). *For every $`h \in \mathcal H`$,*

```math
R_Q(h) \le R_P(h) + d(P, Q) + \lambda, \qquad \lambda = \inf_{h^* \in \mathcal H} \bigl( R_P(h^*) + R_Q(h^*) \bigr).
```

*Proof.* The disagreement of classifiers satisfies the triangle inequality. For every $`h^* \in \mathcal H`$,

```math
R_Q(h) \le \varepsilon_Q(h, h^*) + R_Q(h^*) \le \varepsilon_P(h, h^*) + d(P, Q) + R_Q(h^*) \le R_P(h) + R_P(h^*) + d(P, Q) + R_Q(h^*).
```

The infimum over $`h^*`$ gives the statement. $`\blacksquare`$

The bound separates three quantities. The source risk is estimated by cross-validation. The discrepancy depends only on the images and can be estimated without labels. The joint error $`\lambda`$ requires labels from both domains. If $`\lambda`$ is large, no classifier in $`\mathcal H`$ performs well on both domains, and a small source risk together with a small discrepancy does not imply a small target risk. A reduction of $`d(P, Q)`$ is therefore not sufficient for successful adaptation, and it can increase $`\lambda`$ (Zhao et al., 2019). Without assumptions that relate the domains, unlabelled target data do not permit adaptation in general (Ben-David, Lu, Luu and Pál, 2010).

The study does not evaluate the right-hand side of the bound as a prediction of the target risk. For high-dimensional features the bound is typically above one. It serves to determine which quantities have to be measured. The study reports the source risk, a proxy for the discrepancy, and an estimate of the joint error from a classifier that is trained with labels from both domains.

**Proposition 1** (derived). *Let $`g`$ be a classifier of the domain with error rates $`e_P = P(g(X) = \text{target})`$ and $`e_Q = Q(g(X) = \text{source})`$. The total variation distance of the distributions of $`X`$ satisfies*

```math
d_{\mathrm{TV}}(P_X, Q_X) \ge 1 - e_P - e_Q .
```

*Proof.* Let $`A`$ be the set of images that $`g`$ assigns to the source. Then $`P(A) - Q(A) = (1 - e_P) - e_Q`$, and the total variation distance is the supremum of $`|P(A) - Q(A)|`$ over all measurable sets. $`\blacksquare`$

The proxy distance $`2(1 - 2e)`$ with $`e = (e_P + e_Q)/2`$, introduced by Ben-David and co-authors (2007), is thus twice a lower bound of the total variation distance. A domain classifier with an error close to zero shows that the total variation distance is close to one. It does not show that the supports of the two distributions are disjoint. Two normal distributions with the same covariance matrix have the same support for every distance $`\delta`$ between their means in units of the standard deviation, while their total variation distance $`2\Phi(\delta/2) - 1`$ approaches one as $`\delta`$ grows. The consequence of a small error is a small overlap, which Section 8 quantifies.

## 4. Alignment of feature distributions

Let $`Z = \phi(X) \in \mathbb R^d`$ be the output of a fixed network. Let $`\mu_P, \Sigma_P`$ and $`\mu_Q, \Sigma_Q`$ denote its means and covariances. The alignment methods of the study apply an affine map

```math
T(z) = A^\top (z - \mu_P) + \mu_Q
```

to the source features and train the classifier on $`(T(Z), Y)`$. The mean alignment uses $`A = I`$. The diagonal alignment uses the ratios of the standard deviations of each coordinate. Two further choices match the complete covariance.

**Theorem 2** (Sun, Feng and Saenko, 2016, established). *If $`\Sigma_P`$ is positive definite, $`A = \Sigma_P^{-1/2} \Sigma_Q^{1/2}`$ attains the minimum of $`\lVert A^\top \Sigma_P A - \Sigma_Q \rVert_F`$, and this minimum is zero.*

The solution is not unique. For every orthogonal matrix $`U`$, the matrix $`\Sigma_P^{-1/2} U \Sigma_Q^{1/2}`$ also attains zero. The covariance does not determine the rotation, and the rotation determines how the classes are placed in the target space. This motivates the second choice.

**Theorem 3** (Dowson and Landau, 1982; Olkin and Pukelsheim, 1982, established). *Among all maps that transform a normal distribution with covariance $`\Sigma_P`$ into one with covariance $`\Sigma_Q`$, the matrix*

```math
A = \Sigma_P^{-1/2} \bigl( \Sigma_P^{1/2} \Sigma_Q \Sigma_P^{1/2} \bigr)^{1/2} \Sigma_P^{-1/2}
```

*minimizes the mean squared displacement $`\mathbb E \lVert T(Z) - Z \rVert^2`$.*

The first choice is called CORAL and the second optimal transport in the experiments. They coincide when the two covariance matrices commute.

Both require the inverse of an estimated covariance matrix. With $`n`$ observations in dimension $`d`$ the sample covariance has rank at most $`n - 1`$, and its small eigenvalues are strongly biased towards zero when $`d/n`$ is not small. The inverse square root amplifies them. All covariance matrices are therefore replaced by $`(1 - \rho)\,\hat\Sigma + \rho\, \frac{\mathrm{tr} \hat\Sigma}{d}\, I`$ with the intensity $`\rho`$ of Ledoit and Wolf (2004), which is computed from the features alone. The condition number is then at most $`1 + d (1 - \rho)/\rho`$. The cost is $`O(n d^2)`$ for the covariances and $`O(d^3)`$ for the eigenvalue decompositions.

**Proposition 2** (derived). *Let $`\mathcal H`$ be the class of classifiers $`h(z) = \arg\max_y (w_y^\top z + b_y)`$ and let $`T`$ be an invertible affine map. Then $`\{ h \circ T : h \in \mathcal H \} = \mathcal H`$. Consequently $`\inf_{h \in \mathcal H} R_Q(h)`$ is the same before and after an alignment.*

*Proof.* If $`T(z) = A^\top z + c`$, then $`w_y^\top T(z) + b_y = (A w_y)^\top z + (w_y^\top c + b_y)`$, so $`h \circ T \in \mathcal H`$. Conversely, $`h = (h \circ T^{-1}) \circ T`$ with $`h \circ T^{-1} \in \mathcal H`$ by the same argument. $`\blacksquare`$

An affine alignment changes which linear classifier is selected by the source data. It does not change what a linear classifier can achieve on the target domain. The target risk of a classifier $`\hat h`$ trained on source data can be decomposed as

```math
R_Q(\hat h) = \underbrace{\inf_{h \in \mathcal H} R_Q(h)}_{\text{limit of the representation}} + \underbrace{R_Q(\hat h) - \inf_{h \in \mathcal H} R_Q(h)}_{\text{transfer gap}} .
```

Alignment can reduce only the second term, whereas a different representation can change both. The experiments estimate the first term with a classifier trained on labelled target images. This reference is not a competitor of the other methods, because it uses information that they do not receive.

**Proposition 3** (derived; alignment under label shift). *Let $`K = 2`$ with $`Z \mid Y = y`$ normally distributed with mean $`\mu_y`$ and a common covariance $`\Sigma`$ in both domains, so that only the class proportions differ. Let $`\pi`$ and $`\rho`$ be the proportions of class 1 in the source and in the target. Let $`\Delta^2 = (\mu_1 - \mu_0)^\top \Sigma^{-1} (\mu_1 - \mu_0)`$. The classifier that is optimal for the balanced risk on the source has the balanced target risk $`\Phi(-\Delta/2)`$. After mean alignment the balanced target risk is*

```math
\frac{1}{2} \Phi\Bigl( -\frac{\Delta}{2} + (\rho - \pi) \Delta \Bigr) + \frac{1}{2} \Phi\Bigl( -\frac{\Delta}{2} - (\rho - \pi) \Delta \Bigr) ,
```

*which is strictly larger whenever $`\rho \ne \pi`$ and $`\Delta > 0`$.*

*Proof.* The optimal classifier compares the discriminant $`s(z) = (\mu_1 - \mu_0)^\top \Sigma^{-1} (z - \frac{\mu_0 + \mu_1}{2})`$ with zero. In class $`y`$, $`s(Z)`$ is normally distributed with mean $`\pm \Delta^2/2`$ and variance $`\Delta^2`$, which gives the first value in both domains. The means of the domains are $`\mu_P = \mu_0 + \pi(\mu_1 - \mu_0)`$ and $`\mu_Q = \mu_0 + \rho(\mu_1 - \mu_0)`$. Mean alignment translates the source features, and hence the decision boundary, by $`(\rho - \pi)(\mu_1 - \mu_0)`$, which changes the threshold for $`s`$ from zero to $`(\rho - \pi) \Delta^2`$. The error of class 1 is then $`\Phi\bigl( ((\rho - \pi)\Delta^2 - \Delta^2/2)/\Delta \bigr)`$ and the error of class 0 is $`\Phi\bigl( (-(\rho - \pi)\Delta^2 - \Delta^2/2)/\Delta \bigr)`$. Their mean is the stated value. For $`t = (\rho - \pi) \Delta`$ the derivative of $`\Phi(-\Delta/2 + t) + \Phi(-\Delta/2 - t)`$ with respect to $`t`$ is $`\varphi(t - \Delta/2) - \varphi(t + \Delta/2)`$, which is positive for $`t > 0`$, and the function is even in $`t`$. $`\blacksquare`$

Alignment is therefore harmful when the domains differ only in their class proportions. For a fixed separation $`\Delta`$ the excess risk

```math
e(\Delta, t) = \frac{1}{2} \Phi\Bigl( -\frac{\Delta}{2} + t \Delta \Bigr) + \frac{1}{2} \Phi\Bigl( -\frac{\Delta}{2} - t \Delta \Bigr) - \Phi\Bigl( -\frac{\Delta}{2} \Bigr), \qquad t = \rho - \pi ,
```

increases strictly with the difference $`|t|`$ of the proportions, which the last step of the proof shows. It is not monotone in the separation for a fixed $`t`$. It is zero for $`\Delta = 0`$. For $`\Delta \to \infty`$ it tends to zero if $`|t| < 1/2`$, because both arguments then tend to $`-\infty`$, to $`1/4`$ if $`|t| = 1/2`$ and to $`1/2`$ if $`|t| > 1/2`$. With $`t = 0.25`$ the excess risk is 2.9, 5.7, 1.1 and 0.0 percentage points for $`\Delta = 2, 4, 8, 16`$, and its maximum of 5.8 points is attained near $`\Delta = 3.7`$. A shift of the class proportions is consequently most harmful for classes of intermediate separation. For $`|\rho - \pi| > 1/2`$ the boundary lies beyond the mean of one class. The proposition describes negative transfer in the simplest case. In practice class proportions and class-conditional distributions change together, and the experiments measure the balance of the two effects by varying the class proportions of the adaptation partition.

The maximum mean discrepancy with a characteristic kernel $`k`$ is a distance between distributions,

```math
\mathrm{MMD}^2(P_Z, Q_Z) = \mathbb E\, k(Z, Z') + \mathbb E\, k(W, W') - 2\, \mathbb E\, k(Z, W), \qquad Z, Z' \sim P_Z,\; W, W' \sim Q_Z ,
```

and has an unbiased estimator (Gretton et al., 2012). The study uses it to measure how much of the difference between the domains remains after an alignment of the first two moments. It is not used as a training objective, because the representations are fixed.

## 5. Calibration

A probabilistic classifier $`f`$ is calibrated in the sense of the predicted class on $`Q`$ if $`Q(Y = \hat y(X) \mid \max_y f_y(X) = c) = c`$ for almost every $`c`$ (Guo et al., 2017). The expected calibration error is the mean absolute difference of the two sides.

**Proposition 4** (derived). *If $`f(x) = P(Y \mid X = x)`$ and $`P(Y \mid X) = Q(Y \mid X)`$ holds $`Q_X`$-almost everywhere, $`f`$ is calibrated on $`Q`$. Without the second condition, calibration on $`P`$ implies no bound on the calibration error on $`Q`$ other than the trivial bound of one.*

*Proof.* Under the two conditions $`Q(Y = \hat y(X) \mid X) = \max_y f_y(X)`$, and conditioning on the maximum gives the first statement. For the second, let $`f`$ be a classifier with $`\max_y f_y(x) = 1`$ that is always correct on $`P`$. It is calibrated on $`P`$. If $`Q_X`$ has the same distribution of images and the labels are changed so that $`f`$ is never correct, the calibration error on $`Q`$ is one. $`\blacksquare`$

The first condition requires the exact posterior probabilities also in regions where $`P_X`$ has no mass. A trained classifier does not satisfy it outside the support of its training data. Temperature scaling on source data therefore corrects the confidence for source images only. Temperature scaling on labelled target images corrects the average confidence on the target domain and cannot change the predicted classes.

## 6. Sampling model

The guarantees of the following sections refer to a population and to a way of drawing from it. Both are stated here, because the construction of the partitions determines only a part of them.

A stratum is a class on one acquisition day for the two blights, and the healthy class in the second half of January 2023. In the first target collection, the acquisition groups of each stratum were permuted at random and divided among the selection, calibration and test partitions in fixed proportions. A partition therefore contains a fixed number $`G_h`$ of groups from each stratum $`h`$, and at most $`M = 5`$ photographs of each group. These photographs were chosen at random within the group, and no group lost all of them when the classes were reduced to equal numbers. For group $`g`$ let $`N_g`$ be the number of its photographs, $`A_g`$ the number of those that a selective classifier answers and $`E_g`$ the number of errors among these answers.

Three properties have to be distinguished. The first is established by the design: by the random permutation, the groups of one stratum are exchangeable between the partitions. It does not extend to groups of different strata, whose distributions differ. The second is an assumption.

**Assumption 1.** *The groups are independent. The groups of one stratum are identically distributed, and they represent the photographs of this class that could have been acquired under the conditions of this stratum.*

No division of a data set can establish this assumption. Two groups can show neighbouring plants, and all groups of a day share the farm, the weather and the device. Let $`D`$ denote these common conditions of the sampled days. Assumption 1 is made conditionally on $`D`$, so every probability and every expectation in Sections 6 to 8 refers to repeated sampling of groups on the same days. Section 9 treats $`D`$ as random. The third property is a transfer of the results to other days, regions or devices. It follows neither from the design nor from Assumption 1, and the second target collection shows that it does not hold here.

Under Assumption 1 the groups of a partition are independent and not identically distributed. A partition is not a sample of independent and identically distributed photographs, and statements that require such a sample are not used for it. The statements below require either independent groups with arbitrary distributions or a hypothetical population in which the stratum of a group is itself random, and each of them names its requirement.

**Weights of the photographs.** The error rate of the answers depends on the weights of the photographs. In repeated sampling with the fixed numbers $`G_h`$, the two natural definitions are

```math
r_{\mathrm{ph}} = \frac{\sum_g \mathbb E\, E_g}{\sum_g \mathbb E\, A_g}, \qquad r_{\mathrm{gr}} = \frac{\sum_g \mathbb E\, [E_g / N_g]}{\sum_g \mathbb E\, [A_g / N_g]} .
```

The first is the error rate of a random answered photograph of the partition, in which a group has at most $`M`$ photographs. The second is that of a random photograph from a random group. They coincide if the size of a group is unrelated to the correctness of its answers, and they can differ by any amount otherwise. If 1,000 groups with one photograph are classified correctly and 70 groups with five photographs are not, then $`r_{\mathrm{gr}} = 70/1070 = 6.5\%`$ and $`r_{\mathrm{ph}} = 350/1350 = 25.9\%`$. The same distinction applies to the accuracy, the Brier score, the calibration error and the coverage. The [external criteria](promotion.md) refer to photographs and are tested as follows.

**Proposition 5** (derived; test for sums over groups). *Let $`Z_1, \dots, Z_G`$ be independent with $`Z_g \ge -c`$ for a constant $`c > 0`$ and $`\sum_g \mathbb E Z_g \le 0`$. For every $`b \in (0, 1)`$ the product $`W = \prod_g (1 + b Z_g / c)`$ is positive and has expectation at most one, so $`\mathbb P(W \ge 1/\alpha) \le \alpha`$.*

*Proof.* Each factor is at least $`1 - b > 0`$. By independence and $`1 + x \le e^x`$, $`\mathbb E W = \prod_g (1 + b\, \mathbb E Z_g / c) \le \exp\bigl( \frac{b}{c} \sum_g \mathbb E Z_g \bigr) \le 1`$. Markov's inequality gives the second statement. $`\blacksquare`$

The groups need neither the same distribution nor the same size. For the hypothesis $`r_{\mathrm{ph}} \ge r`$ the choice $`Z_g = (r A_g - E_g)/M`$ with $`c = 1 - r`$ satisfies the conditions, because $`\sum_g \mathbb E[r A_g - E_g] \le 0`$ is the hypothesis and $`r A_g - E_g \ge -(1 - r) A_g \ge -(1 - r) M`$. For a coverage of photographs of at most $`\kappa`$ it is $`Z_g = (A_g - \kappa N_g)/M`$ with $`c = \kappa`$. For a loss of at least $`m`$ in the accuracy, in the recall of a class or in the Brier score scaled to $`[0, 1]`$, let $`T_g`$ be the sum of the paired differences over the photographs of the group. Then $`Z_g = (T_g + m N_g)/M`$ with $`c = 1 - m`$. The division by the constant $`M`$ instead of $`N_g`$ is essential, because the means $`T_g / N_g`$ would refer to $`r_{\mathrm{gr}}`$.

## 7. Selective classification

A selective classifier consists of a classifier $`h`$, a score $`s : \mathcal X \to \mathbb R`$ and a threshold $`t`$. It answers when $`s(X) \ge t`$. Its coverage and its selective risk on $`Q`$ are

```math
c(t) = Q(s(X) \ge t), \qquad r(t) = Q\bigl( h(X) \ne Y \mid s(X) \ge t \bigr)
```

(El-Yaniv and Wiener, 2010). The area under the risk-coverage curve summarizes both over all thresholds. Its minimum for a given error rate is attained when every correct answer has a higher score than every error, and the excess over this minimum measures the quality of the score separately from the accuracy of the classifier (Geifman, Uziel and El-Yaniv, 2019).

A small selective risk at a small coverage does not constitute successful adaptation. A classifier that rejects nearly all target images may have a small risk on the remainder, while it provides no information for the images that were submitted. The study therefore reports the coverage with every selective risk, and for each class.

A threshold that is selected on data requires a correction for the selection. The following procedure combines an exact binomial test with the principle of fixed-sequence testing of Angelopoulos and co-authors (2021). It accounts for the dependence between images of the same acquisition group.

One image is drawn from each group of the calibration partition, uniformly at random and independently of the scores and the labels. The drawn images have the weights of $`r_{\mathrm{gr}}`$. If instead a group with $`N_g`$ photographs takes part with probability $`N_g / M`$ and then contributes one random photograph, every photograph is drawn with the same probability $`1/M`$, and the drawn images have the weights of $`r_{\mathrm{ph}}`$. The statements hold for both ways of drawing, with the corresponding risk. At the threshold $`t`$, let $`M(t)`$ be the number of drawn images that are answered and $`K(t)`$ the number of errors among them. For a risk limit $`r`$ define

```math
p(t) = \mathbb P\bigl( \mathrm{Bin}(m, r) \le k \bigr) \quad \text{at } m = M(t),\ k = K(t), \qquad p(t) = 1 \text{ if } M(t) = 0 .
```

Let $`t_1 > t_2 > \dots > t_J`$ be thresholds that are fixed without the calibration partition, and let $`\hat t`$ be the last threshold in the sequence before the first $`j`$ with $`p(t_j) > \alpha`$.

**Proposition 6** (derived; random strata). *Let the drawn images be independent and identically distributed, which holds in a population in which the stratum of each group is random. Let $`r(t)`$ be the selective risk of a drawn image. The probability that $`\hat t`$ exists and that $`r(\hat t) \ge r`$ is at most $`\alpha`$.*

*Proof.* Conditionally on $`M(t_j) = m`$, the number of errors $`K(t_j)`$ follows the distribution $`\mathrm{Bin}(m, r(t_j))`$. If $`r(t_j) \ge r`$, this distribution is stochastically larger than $`\mathrm{Bin}(m, r)`$, so $`\mathbb P(p(t_j) \le \alpha \mid M(t_j) = m) \le \alpha`$ for every $`m`$, and the same bound holds without the condition. Let $`j_0`$ be the smallest index with $`r(t_{j_0}) \ge r`$. If $`r(\hat t) \ge r`$ with $`\hat t = t_j`$, then $`j \ge j_0`$. The procedure reaches $`t_j`$ only if $`p(t_i) \le \alpha`$ for all $`i \le j`$, in particular for $`i = j_0`$. The index $`j_0`$ is determined by the population and not by the sample, so the probability of this event is at most $`\alpha`$. $`\blacksquare`$

The calibration partition has fixed numbers of groups in each stratum, and its images are not identically distributed. The same procedure has a guarantee for this design, with a risk that refers to the strata and scores that were drawn. Let $`S_i`$ be the score and $`h_i`$ the stratum of the drawn image $`i`$, let $`\eta_i`$ be the conditional probability of an error given $`S_i`$ and $`h_i`$, and let

```math
\bar r(t) = \frac{1}{M(t)} \sum_{i : S_i \ge t} \eta_i
```

be the mean error probability of the answered images.

**Proposition 7** (derived; fixed strata). *Let the drawn images be independent with arbitrary distributions, $`\alpha < 1/4`$ and $`0 < r < 1/2`$. The probability that $`\hat t`$ exists and that $`\bar r(\hat t) \ge r`$ is at most $`\alpha`$, also conditionally on all scores.*

*Proof.* Condition on the scores and the strata. Then the sets of answered images, $`M(t_j)`$ and $`\bar r(t_j)`$ are fixed, and the errors are independent Bernoulli variables with the probabilities $`\eta_i`$. Consider a threshold with $`m = M(t_j)`$ and $`q = \bar r(t_j) \ge r`$, and let $`k^*`$ be the largest $`k`$ with $`\mathbb P(\mathrm{Bin}(m, r) \le k) \le \alpha`$. If no such $`k`$ exists, the threshold is never certified. For $`m \ge 2`$ the probability $`\mathbb P(\mathrm{Bin}(m, r) \le mr)`$ exceeds $`1/4`$ (Greenberg and Mohri, 2014, applied to $`m - \mathrm{Bin}(m, r)`$), and for $`m = 1`$ it is $`1 - r > 1/2`$. Hence $`k^* < \lfloor mr \rfloor`$ and $`k^* \le mr - 1 \le mq - 1`$. In this range, a sum of independent Bernoulli variables with mean $`mq`$ satisfies $`\mathbb P(K \le k^*) \le \mathbb P(\mathrm{Bin}(m, q) \le k^*)`$ (Hoeffding, 1956, Theorem 4). The right-hand side is at most $`\mathbb P(\mathrm{Bin}(m, r) \le k^*) \le \alpha`$, since $`q \ge r`$. The argument for the sequence of thresholds is the one of Proposition 6, where $`j_0`$ is now determined by the scores and the strata. $`\blacksquare`$

Both propositions remain valid if the score of a photograph that the novelty test rejects is set to $`-\infty`$, provided that the novelty test was fitted without the calibration partition. The certificate then refers to the complete policy of the service, which answers only familiar photographs with a sufficient probability.

The quantity $`\bar r(t)`$ of Proposition 7 is the mean conditional risk of the images that were drawn. It is not the risk $`r_{\mathrm{ph}}`$ or $`r_{\mathrm{gr}}`$ of Section 6, which are expectations over repeated samples, and it changes with the draw. This has a consequence for the combination of several draws. For p-values $`p_1, \dots, p_B`$ that are valid for one common hypothesis, twice their mean is again a p-value, whatever the dependence between them (Rüschendorf, 1982; Vovk and Wang, 2020). In the population of Proposition 6, every draw tests the same hypothesis, and the combination is valid. In the setting of Proposition 7, each draw has its own hypothesis, and the combination has no interpretation as a test. The study reports it, together with the proportion of draws in which a threshold is certified, as a description of the dependence on the draw.

A statement about the risk $`r_{\mathrm{ph}}`$ under the design with fixed strata requires neither a draw nor a hypothetical population. Let $`A_g(t)`$ and $`E_g(t)`$ be the numbers of answers and errors in group $`g`$ at the threshold $`t`$, let $`r_{\mathrm{ph}}(t) = \sum_g \mathbb E E_g(t) / \sum_g \mathbb E A_g(t)`$, and let $`W(t)`$ be the mean over the three values of $`b`$ of

```math
W_b(t) = \prod_g \Bigl( 1 + \frac{b}{1 - r} \cdot \frac{r A_g(t) - E_g(t)}{M} \Bigr) .
```

Let $`\hat t`$ be the last threshold in the sequence $`t_1 > \dots > t_J`$ before the first $`j`$ with $`W(t_j) < 1/\alpha`$.

**Proposition 8** (derived; sums over groups, fixed strata). *Let the groups of the calibration partition be independent with at most $`M`$ photographs each, with arbitrary distributions. The probability that $`\hat t`$ exists and that $`r_{\mathrm{ph}}(\hat t) \ge r`$ is at most $`\alpha`$.*

*Proof.* A threshold at which no photograph is answered with positive probability has $`W(t) = 1`$ and is never certified. Among the others, let $`j_0`$ be the smallest index with $`r_{\mathrm{ph}}(t_{j_0}) \ge r`$. It is determined by the distributions of the groups and not by the sample. At $`t_{j_0}`$ the expectations of $`r A_g - E_g`$ have a sum of at most zero, and $`r A_g - E_g \ge -(1 - r) M`$, so each $`W_b(t_{j_0})`$ has expectation at most one by Proposition 5, and the same holds for their mean. Markov's inequality gives $`\mathbb P(W(t_{j_0}) \ge 1/\alpha) \le \alpha`$. If $`r_{\mathrm{ph}}(\hat t) \ge r`$, the sequence passed $`t_{j_0}`$, which requires this event. $`\blacksquare`$

Among the certificates of this section, only the one of Proposition 8 makes a statement about the risk in repeated samples from the design that was carried out. The [external criteria](promotion.md) therefore use it, and the report gives it beside the binomial certificates of the protocol.

Each certificate holds for one method and one limit with probability $`1 - \alpha`$. The study computes nine of them, for three methods and three limits. All of them hold together with probability $`1 - \alpha`$ if each is computed at the level $`\alpha / 9`$, by the inequality of Bonferroni, and the report states which ones remain.

The binomial test uses one image of each group. At a limit of $`r`$ and without a single error, at least $`\log \alpha / \log(1 - r)`$ answered groups are necessary, which is 59 for $`r = 0.05`$, 29 for $`r = 0.1`$ and 14 for $`r = 0.2`$ at $`\alpha = 0.05`$. The test of Proposition 8 uses all images and requires more groups, because a group with fewer than $`M`$ answers contributes less evidence. If every group has five answers and no error, 80, 39 and 19 groups are necessary for the three limits. With three answers in each group the numbers are 132, 64 and 30.

The guarantees hold for the population from which the calibration groups were drawn, which includes the days. They do not extend to another region, camera or season. A threshold calibrated on the source gives no guarantee on the target.

## 8. Conformal prediction

Let $`S_1, \dots, S_n`$ be nonconformity scores of calibration examples and $`S_{n+1}`$ the score of a new example. If the $`n + 1`$ scores are exchangeable, the prediction set that contains every label whose score is at most the $`\lceil (1 - \alpha)(n + 1) \rceil`$-th smallest calibration score contains the true label with probability at least $`1 - \alpha`$ (Vovk, Gammerman and Shafer, 2005). This is an established result that holds for every distribution and every classifier. Its assumption is exchangeability.

**Proposition 9** (a special case of Barber et al., 2023; proof included for completeness). *If the calibration examples are independent draws from $`P`$ and the new example is an independent draw from $`Q`$, the coverage is at least $`1 - \alpha - d_{\mathrm{TV}}(P, Q)`$.*

*Proof.* Conditionally on the calibration examples, the event that the prediction set contains the true label is an event for the new example alone. Its probabilities under $`P`$ and $`Q`$ differ by at most $`d_{\mathrm{TV}}(P, Q)`$. The expectation over the calibration examples and the coverage under $`P`$ give the statement. $`\blacksquare`$

By Proposition 1, a domain classifier with small errors shows that $`d_{\mathrm{TV}}(P, Q)`$ is close to one. The bound is then vacuous, and calibration on PlantVillage gives no guarantee for the coverage in the field.

**Weighted conformal prediction.** Under covariate shift with a known density ratio $`w = \mathrm dQ_X / \mathrm dP_X`$, a weighted quantile of the calibration scores restores the guarantee (Tibshirani et al., 2019). This result requires that $`Q_X`$ is absolutely continuous with respect to $`P_X`$, and it holds also if the total variation distance is close to one. A distance close to one is therefore no reason to call the method inapplicable. Three other reasons exclude it here.

The first is an insufficient effective overlap. The weighted quantile depends on the calibration examples in proportion to $`w(X_i)`$, and the effective number of examples is

```math
n_{\mathrm{eff}} = \frac{\bigl( \sum_i w(X_i) \bigr)^2}{\sum_i w(X_i)^2}, \qquad \frac{n_{\mathrm{eff}}}{n} \to \frac{(\mathbb E_P\, w)^2}{\mathbb E_P\, w^2} = \frac{1}{\mathbb E_P\, w^2} .
```

For two normal distributions with the same covariance matrix and the distance $`\delta`$ between their means, $`\mathbb E_P\, w^2 = e^{\delta^2}`$. A total variation distance of 0.9 corresponds to $`\delta = 3.3`$ and leaves a proportion of $`2 \cdot 10^{-5}`$ of the examples effective, and a distance of 0.99 leaves $`3 \cdot 10^{-12}`$. The weights then concentrate on very few examples, and the prediction sets contain nearly all classes. The second reason is that the ratio is unknown and would have to be estimated in a space of 384 to 2,048 dimensions, where the errors of the estimate are largest in the regions that determine the quantile. The third reason is that covariate shift itself cannot be verified without labels of the target. The opposite behaviour of the same classifiers for the two blights on the two target collections, which Section 8.4 of the [report](report.md) describes, gives no support for it. The study estimates $`n_{\mathrm{eff}}`$ for several penalties of the domain classifier and reports it as a measure of the overlap.

**Conformal prediction with fixed strata.** The study calibrates on the target calibration partition, with one random photograph of each group. These scores are not exchangeable as a whole, because their strata have different distributions and fixed sizes.

**Proposition 10** (derived). *Let $`S_1, \dots, S_n`$ be independent, let the scores of one stratum $`h`$ be identically distributed, and let $`n_h`$ be their number. Let the new example belong to the stratum $`h`$ with probability $`n_h / n`$, and let its score be independent of the others with the distribution of this stratum. The prediction set with the limit $`S_{(k)}`$, $`k = \lceil (1 - \alpha)(n + 1) \rceil \le n`$, contains the true label with probability at least $`(k - 1)/n \ge 1 - \alpha - \alpha / n`$.*

*Proof.* Let $`I`$ be uniform on $`\{1, \dots, n\}`$ and independent of the scores. The stratum of example $`I`$ has the distribution of the stratum of the new example, so let the new score $`S'`$ be drawn from the stratum of $`I`$. Conditionally on $`I = i`$, the scores $`S_i`$ and $`S'`$ are exchangeable given all others. The probability that $`S'`$ does not exceed the $`k`$-th smallest of $`S_1, \dots, S_n`$ therefore equals the probability that $`S_i`$ does not exceed the $`k`$-th smallest element of $`\{S_j : j \ne i\} \cup \{S'\}`$. This is the case if at most $`k - 1`$ elements of that set are smaller than $`S_i`$, and hence if at most $`k - 2`$ of the scores $`S_j`$, $`j \ne i`$, are. At least $`k - 1`$ of the $`n`$ indices have this property in every sample, so the probability is at least $`(k - 1)/n`$ on average over $`I`$. $`\blacksquare`$

The statement is marginal over the strata in the proportions of the calibration partition and over the draw of the calibration examples. It does not hold for each class or each day separately. By the random permutation of Section 6 it also applies to the groups of the test partition, which have the same proportions up to rounding. For photographs from other days it requires Assumption 1 and its extension to these days.

The sets that are calibrated on PlantVillage have no such property, not even for new leaves of PlantVillage. Their scores originate from cross-validation, so they were computed by five classifiers that differ from the one applied to the target, and the scores of different folds are neither independent nor exchangeable with a score of the final classifier. The results for split conformal prediction do not apply to a quantile of these pooled scores, and the methods that are designed for cross-validation have a different construction and a weaker guarantee (Barber et al., 2021). The study reports the coverage obtained from source calibration as a description and claims no nominal level for it.

## 9. Dependence between days

The groups of one day share conditions that no analysis within this day can reveal. Let the day $`d`$ have the conditions $`D_d`$, and let $`\rho(D_d)`$ be the error rate of a fixed classifier on photographs that are acquired under them. The results of Sections 6 to 8 concern the average of $`\rho(D_d)`$ over the sampled days, with the weights of the partition. A statement about other days concerns a different quantity, for example the mean $`\mathbb E\, \rho(D)`$ over a population of days, and its precision is limited by the number of sampled days and not by the number of photographs.

**Proposition 11** (derived; number of days). *Let the conditions $`D_1, \dots, D_m`$ be independent draws from an unknown population of days. Consider any procedure that states $`\mathbb E\, \rho(D) < r`$ whenever no error is observed on the $`m`$ days, and that makes this statement in error with probability at most $`\alpha`$ for every population. Then $`(1 - r)^m \le \alpha`$, for any number of photographs on each day.*

*Proof.* Consider a population in which the classifier fails on every photograph of a day with probability $`r`$ and on none otherwise. Its mean error rate is $`r`$, so the statement is an error. With probability $`(1 - r)^m`$ no sampled day is of the first kind, no error is observed, and the procedure makes the statement. $`\blacksquare`$

At $`\alpha = 0.05`$, a limit of 5%, 10% or 20% for other days requires at least 59, 29 or 14 days without a single error. Conversely, $`m`$ days can support no limit below $`1 - \alpha^{1/m}`$, which is 63% for three days, 39% for six and 28% for nine. The evaluation partitions contain three days with photographs of the blights and six with healthy leaves. No method of analysis can extend their certificates of 20% to other days, and a larger number of photographs from the same days would not change this.

The study therefore reports the dependence between days as a description, with the class and its days as separate strata. The blights were photographed on the same three days and the healthy leaves on six others, so a day is a unit for both blights together.

*Homogeneity.* Within a class, the groups are permuted among its days, and each day keeps its number of groups. If the groups of a class are exchangeable between its days, all permutations are equally probable, and the rank of the observed variation of the daily means among them gives a valid p-value.

*Intervals.* A balanced accuracy is a mean of ratios. Let $`u_i`$ be the weight of photograph $`i`$ times the difference between its result and the mean of its class, and let $`U_d`$ be the sum of $`u_i`$ over day $`d`$. The variance is estimated by $`\sum_h \frac{m_h}{m_h - 1} \sum_{d \in h} U_d^2`$ over the two strata of days with $`m_h`$ days, and the degrees of freedom by the approximation of Satterthwaite (1946). The interval is approximate, and its derivation requires daily effects that are approximately normal, which three days cannot verify. In simulations with three days for the blights, six for the healthy leaves, 36 photographs of each class on each of its days and normal effects of the days, it covers the mean in 93% to 94% of the repetitions. Intervals with groups as units cover it in 87%, 71% and 57% if the standard deviation between days is 5, 10 and 15 percentage points. A second interval resamples the days and then the groups within each day. It tends to be too short for three days, because a sample of three days with replacement contains fewer than three different ones with a probability of 78%.

*Comparisons.* If two methods are exchangeable on every day, the sign of the difference on each day is arbitrary, and the 512 assignments of signs to nine days are equally probable. The proportion of assignments with a difference at least as large as the observed one is an exact p-value. It cannot be smaller than $`2/512 = 0.4\%`$.

## 10. Guarantees over the life of a model

The previous statements concern single decisions. A model passes through a sequence of them: several candidates are evaluated on the same photographs, one of them is released with a threshold, and the service then monitors its images until it raises an alarm. This section combines the statements under assumptions that refer to the complete sequence.

The registry evaluates candidates for the field only after a declaration. The declaration of test partition $`j`$ fixes the candidates $`h_{j1}, \dots, h_{jK_j}`$ and their order, the limits of all criteria, the served model with which they are compared, and the photographs. No photograph of the test partition may occur in a data set that was examined before. The candidate in position $`k`$ is tested at the level $`\alpha_k = \alpha / (k (k + 1))`$, and the declaration ends with the first release. Let $`\mathcal F_j`$ describe everything that is known at the time of the declaration, together with the selection and calibration partitions, from which the thresholds follow.

**Assumption 2.** *Conditionally on $`\mathcal F_j`$, the groups of test partition $`j`$ are independent with at most $`M`$ photographs each.*

**Assumption 3.** *The bundle that is deployed is the one that was evaluated, and it gives the same answers.*

**Assumption 4.** *After a release and until the images change, the p-value $`p_t`$ of every image is valid conditionally on all previous images, so that $`\mathbb E [ f(p_t) \mid p_1, \dots, p_{t-1} ] \le 1`$ for the decreasing densities $`f`$ of the [monitor](../statistics.md).*

For the p-values of the service, Assumption 4 holds with probability at least 0.95 over the calibration leaves of the novelty test if the images show different leaves from the training distribution. A candidate is called inadmissible if it violates at least one statistical criterion, with expectations conditional on $`\mathcal F_j`$. The criteria are those of the [promotion rules](promotion.md): accuracy, recall of each class and Brier score relative to the served model, and the selective risk and the coverage of the complete policy.

**Theorem 4** (derived). *Under Assumptions 2 to 4, the following statements hold.*

*(i) For every test partition, the probability that an inadmissible candidate is released is at most $`\alpha`$, whatever the number of its candidates. With probability at least $`1 - \alpha`$, a model that is released from this partition satisfies all criteria together, which includes a selective risk below $`r`$ at its threshold.*

*(ii) Over $`J`$ test partitions, the expected number of inadmissible releases is at most $`J \alpha`$.*

*(iii) After a release, let $`\tau`$ be the number of images until the first alarm of the monitor with the limit $`c`$ while the images have not changed. Then $`\mathbb E\, \tau \ge c`$, and $`\mathbb P(\tau \le n) \le n / c`$ for every $`n`$.*

*(iv) The probability that an inadmissible model is released from a test partition, or that a false alarm occurs among the first $`n`$ images after its release, is at most $`\alpha + n / c`$.*

*Proof.* (i) Condition on $`\mathcal F_j`$. The candidates, their order, their thresholds, the served model and the limits are then fixed, and the groups of the test partition are independent. Consider the candidate in position $`k`$ and suppose that it violates a criterion. The e-value of this criterion has expectation at most one by Proposition 5, and it has to reach $`1/\alpha_k`$ for a release, which has probability at most $`\alpha_k`$. The sum over all positions is at most $`\alpha \sum_k \bigl( \frac{1}{k} - \frac{1}{k+1} \bigr) \le \alpha`$. The results of earlier candidates may be known when a later one is evaluated, and the order in which the declared candidates are evaluated may depend on them, since the bound concerns the union over a fixed list. The expectation over $`\mathcal F_j`$ removes the condition. (ii) follows from (i) and the linearity of the expectation. (iii) The statistic of the monitor satisfies $`M_t \le R_t`$ with $`R_t = (R_{t-1} + 1) f(p_t)`$ and $`R_0 = 0`$, and $`R_t - t`$ is a supermartingale. At the time $`\tau \wedge n`$ this gives $`c\, \mathbb P(\tau \le n) \le \mathbb E\, R_{\tau \wedge n} \le \mathbb E (\tau \wedge n) \le n`$, and $`n \to \infty`$ gives $`c \le \mathbb E\, \tau`$ if $`\tau`$ is finite. (iv) is the union of the two events. $`\blacksquare`$

The declaration is the essential condition. A candidate that is developed after the results of a test partition are known depends on this partition, and no bound holds for it. An exception would be a registry that reveals nothing but the word rejected. Until the first release, the candidate in position $`k`$ would then be a fixed function of $`k - 1`$ rejections, and the union bound would extend to candidates that are developed in response to them. The registry stores the values of all criteria, so it does not rely on this argument.

The theorem has limits that its assumptions state. Assumption 2 is conditional on the days of the test partition, so a release is supported for these days, and Proposition 11 determines how many days a wider statement requires. The criteria compare the answers with the published reference labels. They concern the true condition of the plants only as far as these labels are correct, for which the registry requires a [review by experts](labels.md) before a declaration. Assumption 4 fails if many images show the same plant. Finally, part (iii) bounds false alarms and gives no guarantee that a change is detected, because a change that leaves the p-values of the novelty test unaffected produces no evidence.

## 11. Source accuracy and target accuracy

Across many models and data sets, the target accuracy is often an increasing function of the source accuracy (Miller et al., 2021). This regularity is empirical. It does not follow from Theorem 1, and it does not hold for shifts in which the source data contain a feature that predicts the class only in the source domain. The [audit](audit.md) shows that the background of PlantVillage is such a feature. A selection of models by their PlantVillage accuracy is therefore not justified, and the study specifies all choices that affect the target evaluation in the [protocol](protocol.md).

## 12. Open questions

The study does not determine whether the class-conditional distributions of the features change in a way that an affine map can represent. A positive result for one pair of domains does not imply that it holds for another region or season. It is a conjecture that representations learned without labels on large collections of natural images reduce the limit of the representation and the transfer gap at the same time. The experiments estimate both terms for three networks, which is insufficient for a general conclusion.

## References

A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan and L. Lei, Learn then test: calibrating predictive algorithms to achieve risk control, arXiv:2110.01052, 2021. R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani, Predictive inference with the jackknife+, *The Annals of Statistics* 49, 2021. R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani, Conformal prediction beyond exchangeability, *The Annals of Statistics* 51, 2023. S. Ben-David, J. Blitzer, K. Crammer and F. Pereira, Analysis of representations for domain adaptation, *Advances in Neural Information Processing Systems* 19, 2007. S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira and J. W. Vaughan, A theory of learning from different domains, *Machine Learning* 79, 2010. S. Ben-David, T. Lu, T. Luu and D. Pál, Impossibility theorems for domain adaptation, *AISTATS*, 2010. D. C. Dowson and B. V. Landau, The Fréchet distance between multivariate normal distributions, *Journal of Multivariate Analysis* 12, 1982. R. El-Yaniv and Y. Wiener, On the foundations of noise-free selective classification, *Journal of Machine Learning Research* 11, 2010. Y. Geifman, G. Uziel and R. El-Yaniv, Bias-reduced uncertainty estimation for deep neural classifiers, *ICLR*, 2019. S. Greenberg and M. Mohri, Tight lower bound on the probability of a binomial exceeding its expectation, *Statistics and Probability Letters* 86, 2014. A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf and A. Smola, A kernel two-sample test, *Journal of Machine Learning Research* 13, 2012. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, On calibration of modern neural networks, *ICML*, 2017. W. Hoeffding, On the distribution of the number of successes in independent trials, *The Annals of Mathematical Statistics* 27, 1956. O. Ledoit and M. Wolf, A well-conditioned estimator for large-dimensional covariance matrices, *Journal of Multivariate Analysis* 88, 2004. Z. C. Lipton, Y.-X. Wang and A. Smola, Detecting and correcting for label shift with black box predictors, *ICML*, 2018. J. P. Miller, R. Taori, A. Raghunathan, S. Sagawa, P. W. Koh, V. Shankar, P. Liang, Y. Carmon and L. Schmidt, Accuracy on the line: on the strong correlation between out-of-distribution and in-distribution generalization, *ICML*, 2021. I. Olkin and F. Pukelsheim, The distance between two random vectors with given dispersion matrices, *Linear Algebra and its Applications* 48, 1982. L. Rüschendorf, Random variables with maximum sums, *Advances in Applied Probability* 14, 1982. H. Shimodaira, Improving predictive inference under covariate shift by weighting the log-likelihood function, *Journal of Statistical Planning and Inference* 90, 2000. F. E. Satterthwaite, An approximate distribution of estimates of variance components, *Biometrics Bulletin* 2, 1946. B. Sun, J. Feng and K. Saenko, Return of frustratingly easy domain adaptation, *AAAI*, 2016. R. J. Tibshirani, R. F. Barber, E. J. Candès and A. Ramdas, Conformal prediction under covariate shift, *Advances in Neural Information Processing Systems* 32, 2019. V. N. Vapnik, *Statistical Learning Theory*, Wiley, 1998. V. Vovk and R. Wang, Combining p-values via averaging, *Biometrika* 107, 2020. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005. H. Zhao, R. T. des Combes, K. Zhang and G. J. Gordon, On learning invariant representations for domain adaptation, *ICML*, 2019.
