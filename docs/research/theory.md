# Theoretical framework

This chapter defines the quantities that the study measures and states what can and cannot be concluded from them. Each statement is marked as established, with its source, or as derived for this project, with a complete proof. The derived statements are elementary consequences of known results. They are included because the experiments use them directly, and no novelty is claimed for them. Section 13 states for each guarantee which population it concerns, and Section 14 collects the open questions.

Several of the methods are called distribution-free. This term means that they require no parametric family of distributions. It does not mean that they require no assumptions. Each of them requires a way of drawing, such as independence, exchangeability or a random sample, and each guarantee is void if this condition is violated. The statements below name the condition, and Sections 9 and 10 examine what happens without it.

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

The photographs of one leaf are not independent. Let the leaves be independent and identically distributed, and let each have the same number $`m`$ of photographs. For a fixed $`k`$, the $`k`$-th photographs of all leaves are $`n`$ independent observations. The empirical risk is the average over $`k`$ of the risks on these $`m`$ samples, and the supremum of an average is at most the average of the suprema, so the expected largest deviation has the bound for $`n`$ independent observations, where $`n`$ is the number of leaves. For PlantVillage this is 538 instead of 2,152. For the field collections the number of independent units is the number of acquisition groups, which is estimated in the [audit](audit.md).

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

The guarantees hold for the population from which the calibration groups were drawn, which includes the days and the proportions of the classes. They do not extend to another region, camera or season. A threshold calibrated on the source gives no guarantee on the target. Proposition 13 bounds the loss for a change of a given size.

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

## 9. Dependence and distribution shift

### Days and sites

The groups of one day share conditions that no analysis within this day can reveal. Let the day $`d`$ have the conditions $`D_d`$, and let $`\rho(D_d)`$ be the error rate of a fixed classifier on photographs that are acquired under them. The results of Sections 6 to 8 concern the average of $`\rho(D_d)`$ over the sampled days, with the weights of the partition. A statement about other days concerns a different quantity, for example the mean $`\mathbb E\, \rho(D)`$ over a population of days, and its precision is limited by the number of sampled days and not by the number of photographs.

**Proposition 11** (derived; number of days). *Let the conditions $`D_1, \dots, D_m`$ be independent draws from an unknown population of days. Consider any procedure that states $`\mathbb E\, \rho(D) < r`$ whenever no error is observed on the $`m`$ days, and that makes this statement in error with probability at most $`\alpha`$ for every population. Then $`(1 - r)^m \le \alpha`$, for any number of photographs on each day.*

*Proof.* Consider a population in which the classifier fails on every photograph of a day with probability $`r`$ and on none otherwise. Its mean error rate is $`r`$, so the statement is an error. With probability $`(1 - r)^m`$ no sampled day is of the first kind, no error is observed, and the procedure makes the statement. $`\blacksquare`$

At $`\alpha = 0.05`$, a limit of 5%, 10% or 20% for other days requires at least 59, 29 or 14 days without a single error. Conversely, $`m`$ days can support no limit below $`1 - \alpha^{1/m}`$, which is 63% for three days, 39% for six and 28% for nine. The evaluation partitions contain three days with photographs of the blights and six with healthy leaves. No method of analysis can extend their certificates of 20% to other days, and a larger number of photographs from the same days would not change this. The proposition applies in the same way to farms, regions, devices or any other source of common conditions, with the number of sampled sources in the place of $`m`$. The published records do not identify the farms, so no statement about other farms is supported.

The study therefore reports the dependence between days as a description, with the class and its days as separate strata. The blights were photographed on the same three days and the healthy leaves on six others, so a day is a unit for both blights together.

*Homogeneity.* Within a class, the groups are permuted among its days, and each day keeps its number of groups. If the groups of a class are exchangeable between its days, all permutations are equally probable, and the rank of the observed variation of the daily means among them gives a valid p-value.

*Intervals.* A balanced accuracy is a mean of ratios. Let $`u_i`$ be the weight of photograph $`i`$ times the difference between its result and the mean of its class, and let $`U_d`$ be the sum of $`u_i`$ over day $`d`$. The variance is estimated by $`\sum_h \frac{m_h}{m_h - 1} \sum_{d \in h} U_d^2`$ over the two strata of days with $`m_h`$ days, and the degrees of freedom by the approximation of Satterthwaite (1946). The interval is approximate, and its derivation requires daily effects that are approximately normal, which three days cannot verify. In simulations with three days for the blights, six for the healthy leaves, 36 photographs of each class on each of its days and normal effects of the days, it covers the mean in 93% to 94% of the repetitions. Intervals with groups as units cover it in 87%, 71% and 57% if the standard deviation between days is 5, 10 and 15 percentage points. A second interval resamples the days and then the groups within each day. It tends to be too short for three days, because a sample of three days with replacement contains fewer than three different ones with a probability of 78%.

*Comparisons.* If two methods are exchangeable on every day, the sign of the difference on each day is arbitrary, and the 512 assignments of signs to nine days are equally probable. The proportion of assignments with a difference at least as large as the observed one is an exact p-value. It cannot be smaller than $`2/512 = 0.4\%`$.

### Groups that show the same plant

The groups of this study follow from the capture times. Nobody has verified that two groups show different plants, and a photographer who returns to a plant after eleven seconds creates a second group. If the groups of a partition are not independent, Propositions 5, 7 and 8 do not apply. The following statement replaces independence between groups by a weaker condition.

**Proposition 12** (derived; clusters of dependent groups). *Let $`Z_1, \dots, Z_G`$ satisfy $`Z_g \ge -c`$ and $`\sum_g \mathbb E Z_g \le 0`$. Let the indices be divided into independent clusters with at most $`L`$ elements, such as the groups of one plant, with any dependence within a cluster. Then*

```math
\mathbb E \prod_g \Bigl( 1 + \frac{b Z_g}{c} \Bigr)^{1/L} \le 1 \qquad \text{for every } b \in (0, 1).
```

*Proof.* Let $`X_g = 1 + b Z_g / c > 0`$. For a cluster $`C`$ with at most $`L`$ elements, the inequality of Hölder with the exponent $`L`$ for each element, and with the constant one for the missing elements, gives $`\mathbb E \prod_{g \in C} X_g^{1/L} \le \prod_{g \in C} (\mathbb E X_g)^{1/L}`$. The clusters are independent, so the expectation of the complete product is at most $`\prod_g (\mathbb E X_g)^{1/L} \le \exp\bigl( \frac{b}{cL} \sum_g \mathbb E Z_g \bigr) \le 1`$. $`\blacksquare`$

The clusters need not be known, only their largest size. The cost is that the logarithm of the evidence is divided by $`L`$. This gives a sensitivity analysis of each certificate. The evidence for the final method at a risk of 20% is 89.6 if all groups are independent and 7.5 if pairs of groups can show the same plant, and 20 is required. The certificates of this study therefore depend on the assumption that the acquisition groups are independent, which the published data do not permit to verify. A new collection should record an identifier of every plant.

### Changes of the distribution

A certificate for one distribution says something about another one only to the extent to which the two agree. The next statement covers a change of the class proportions, of the images and of the relation between images and labels together. Let $`c > 0`$ be the coverage of a selective classifier on $`Q`$ and $`r`$ its selective risk.

**Proposition 13** (derived; loss of a certificate under a shift). *For every distribution $`Q'`$ on $`\mathcal X \times \mathcal Y`$ with $`d_{\mathrm{TV}}(Q, Q') \le \varepsilon`$ and a positive coverage, the selective risk satisfies $`r' \le r + \varepsilon / c`$. The bound is attained for every $`\varepsilon \le (1 - r) c`$ by a suitable change of the labels.*

*Proof.* Let $`A`$ be the event of an answer and $`E \subseteq A`$ the event of a wrong answer, and write $`Q'(E) = rc + u`$ and $`Q'(A) = c + v`$. Then $`u \le \varepsilon`$ and $`u - v = Q(A \setminus E) - Q'(A \setminus E) \le \varepsilon`$. The claim is $`(rc + u) c \le (c + v)(rc + \varepsilon)`$, that is $`u c \le rcv + \varepsilon c + \varepsilon v`$. For $`v \ge 0`$ it follows from $`u \le \varepsilon`$. For $`v < 0`$ it follows from $`u \le \varepsilon + v`$, because $`c v \le rcv + \varepsilon v`$ is equivalent to $`c \ge rc + \varepsilon`$, and for $`\varepsilon > (1 - r) c`$ the bound exceeds one. For the second statement, exchange the label of correctly answered images with total probability $`\varepsilon`$, which is possible for $`\varepsilon \le (1 - r) c`$. $`\blacksquare`$

Three cases are of interest here. If only the proportions of the classes change from $`\pi`$ to $`\pi'`$, the distance is $`\frac{1}{2} \sum_y |\pi_y - \pi'_y|`$, and the selective risk remains a weighted average of the risks $`r_y`$ of the single classes, so it lies between the smallest and the largest of them. A certificate for equal proportions does not bound the largest. The threshold that is certified for the third method of this study at a limit of 20% answers 31 photographs of healthy leaves in the test partition, and all 31 answers are wrong, while the risk over all classes is 13.1%. In a field with mostly healthy plants the same threshold would have a risk near 100%. A certificate is therefore reported with the risk of each class, and a statement for unknown proportions requires a certificate for each class.

Under covariate shift, the distribution of the images changes and the probability of an error given the image does not. The selective risk can nevertheless move to any value that this probability takes on the answered images. Under concept shift, the labels change for the same images, and no property of the images reveals it. The distance between the distributions is not observable in the last case without labels of the target, and for high-dimensional images the distance between $`P_X`$ and $`Q_X`$ is close to one in this study. The proposition is thus a statement about small deviations, such as a small proportion of wrong labels, and no means to transfer a certificate from the laboratory to the field.

### Images that arrive together

The monitor requires p-values that are valid given all previous images. If one person sends ten photographs of one plant, this condition is violated. It can be restored by treating the photographs that arrive together as one observation.

**Proposition 14** (derived; batches). *Let the images arrive in batches, and let the p-value of every image be valid given all previous batches, with any dependence within a batch. Replace $`f(p_t)`$ in the monitor by the mean of $`f(p)`$ over the images of batch $`t`$. Then the number $`\tau`$ of batches until the first false alarm satisfies $`\mathbb E\, \tau \ge c`$ and $`\mathbb P(\tau \le n) \le n / c`$.*

*Proof.* Given the past, each $`f(p)`$ of the batch has expectation at most one, and so has their mean, by linearity. The process $`R_t`$ of Theorem 4 with the means in the place of $`f(p_t)`$ is therefore dominated in the same way, and the argument is unchanged. $`\blacksquare`$

The command `python -m potato_leaf.monitor --pause SECONDS` applies this version to the log and treats images as one batch if each follows the previous one within the given time. The service itself counts every image, because it cannot know which requests belong together.

## 10. Certification of the reference labels

All criteria for the use of a model in the field compare its answers with published labels. Before a model is evaluated, a panel of independent experts therefore reviews a sample of the photographs, and the published labels have to be confirmed. This section derives the certificate from the way in which the sample is drawn.

Consider the $`N`$ photographs of one class in one collection of the test partition. For photograph $`i`$ let $`x_i = 1`$ if the majority of the panel would confirm the published label and $`x_i = 0`$ otherwise. These values are fixed numbers, which are known only for the photographs that are shown. The panel would confirm $`D = \sum_i x_i`$ labels. The sample consists of $`n`$ photographs, drawn at random without replacement after the manifest was fixed, and $`K`$ of them are confirmed. The only condition on the experts is that their answer to a photograph does not depend on which other photographs are in the sample.

**Proposition 15** (derived from the hypergeometric distribution; finite population). *Let $`L(K)`$ be the smallest $`D' \in \{K, \dots, N - n + K\}`$ for which a hypergeometric variable with the parameters $`N, D', n`$ is at least $`K`$ with probability above $`\alpha`$. Then $`\mathbb P(L(K) > D) \le \alpha`$ for all values $`x_1, \dots, x_N`$.*

*Proof.* The number $`K`$ has the hypergeometric distribution with the parameters $`N, D, n`$, because all subsets of size $`n`$ are equally probable. Let $`k^*`$ be the smallest $`k`$ with $`\mathbb P(K \ge k) \le \alpha`$. Since $`D`$ always lies between $`K`$ and $`N - n + K`$, the event $`L(K) > D`$ requires that $`D`$ does not satisfy the condition in the definition, which means $`K \ge k^*`$. This has probability at most $`\alpha`$. $`\blacksquare`$

The implementation counts a probability that equals $`\alpha`$ up to a relative difference of $`10^{-9}`$ as above $`\alpha`$. Such ties occur, for example if three of six photographs are shown, all three are confirmed and $`\alpha = 1/20`$. The tolerance can only lower the limit, so the statement remains valid, and the result does not depend on the rounding of the processor.

The proof uses no property of the photographs. They may show the same plants, come from different days and have labels of very different reliability, since the only random quantity is the draw. The certificate does not claim more than this. It concerns the $`N`$ photographs on which the release depends, and it says nothing about the labels of other photographs or about the correctness of the panel.

The published labels of a class in a collection are accepted if $`L(K)/N`$ exceeds the limit $`a = 80\%`$. Every class in every collection has to be accepted. If one of these sets has a share of at most $`a`$, the probability that all are accepted is therefore at most $`\alpha`$, whatever their number. The separate treatment is necessary. Let two collections contain 214 photographs of a class each, let all labels of the first and 70% of the labels of the second be confirmed, and let 40 photographs of each be drawn. The common share is 85%. At the level of 2.5% for the first sample, a test of the pooled sample accepts the labels with a probability of 17%, and the separate tests accept those of the second collection with a probability of 0.02%.

The draw has to be random, and nobody may foresee it. The registry therefore creates the seed of the draw after the manifest has been stored and records both in its history. An order that follows from the content of the files alone could be foreseen by the person who assembles the collection. If the investigator chooses the photographs, no certificate exists, because 40 correct labels can be found in nearly every collection.

**A sample of groups.** An alternative is to draw $`n`$ of $`G`$ groups at random and to show one random photograph of each, which gives the experts a larger variety of plants. Let $`c_g`$ be the proportion of confirmed photographs in group $`g`$ and $`\theta`$ the mean of $`c_g`$ over the groups. The number of confirmed photographs is then neither binomial nor hypergeometric.

**Proposition 16** (derived; one photograph of each group). *Let $`\alpha < 1/4`$ and $`1/n < a < 1`$. The test that accepts the labels if $`\mathbb P(\mathrm{Bin}(n, a) \ge K) \le \alpha`$ accepts them with probability at most $`\alpha`$ whenever $`\theta \le a`$, for all values $`c_1, \dots, c_G`$.*

*Proof.* Given the drawn groups, $`K`$ is a sum of independent Bernoulli variables. Its generating function is $`\mathbb E z^K = e_n(u_1, \dots, u_G) / \binom{G}{n}`$ with $`u_g = 1 - c_g + c_g z`$, where $`e_n`$ is the elementary symmetric polynomial of degree $`n`$. Let all $`c_g`$ be positive and let $`z`$ have a positive imaginary part. Then so has every $`u_g`$, and by the theorem of Grace, Walsh and Szegő there is a $`\zeta`$ with a positive imaginary part and $`e_n(u_1, \dots, u_G) = \binom{G}{n} \zeta^n \ne 0`$. The generating function is thus a real polynomial without zeros outside the real line, and the limit $`c_g \to 0`$ preserves this property. Its coefficients are not negative, so its zeros are not positive, and it factors as $`\prod_{j \le n} (1 - p_j + p_j z)`$ with $`p_j \in [0, 1]`$. Hence $`K`$ is distributed as a sum of $`n`$ independent Bernoulli variables with the total mean $`n \theta`$. Let $`k^*`$ be the smallest number that leads to acceptance. Since $`\mathbb P(\mathrm{Bin}(n, a) \ge na) > 1/4`$ for $`a > 1/n`$ (Greenberg and Mohri, 2014), $`k^* \ge na + 1 \ge n\theta + 1`$. In this range the theorem of Hoeffding (1956) that was used for Proposition 7 gives $`\mathbb P(K \ge k^*) \le \mathbb P(\mathrm{Bin}(n, \theta) \ge k^*) \le \mathbb P(\mathrm{Bin}(n, a) \ge k^*) \le \alpha`$. $`\blacksquare`$

The binomial limit is therefore valid without identical distributions, without independence between plants and without replacement. Bancal and Sekatski (2022) analyse the same limit for independent trials with different probabilities and show that it fails for levels above 25% and for a single success. The proposition has two conditions that matter in practice. The parameter $`\theta`$ gives every group the same weight, whereas the criteria of a release refer to photographs, and the two shares can differ by any amount, as Section 6 shows. The test also has to be the binomial one. The hypergeometric limit for $`G`$ groups is invalid if the photographs of a group can disagree. With 70 groups in each of which 80% of the photographs are confirmed, a sample of 40 groups passes the hypergeometric test at a limit of 80% with a probability of 7.6% instead of 5%. Conversely, all photographs of a drawn group may not be counted as independent observations. If 56 of 70 groups have correct labels throughout, and five photographs of each of eight random groups are counted as 40 observations, the binomial test accepts the labels with a probability of 15%.

The registry uses the sample of photographs of Proposition 15, because its share has the weights of the criteria and its level is exact. Stratified samples with unequal sampling fractions require weights. For a proportion $`n_h / N_h`$ of each stratum and the estimate $`\hat\theta = \sum_h \frac{N_h}{N} \frac{K_h}{n_h}`$, the inequality of Hoeffding (1963), whose Theorem 4 extends it to sampling without replacement, gives

```math
\mathbb P\Bigl( \hat\theta - \frac{D}{N} \ge s \Bigr) \le \exp\Bigl( - \frac{2 s^2}{\sum_h (N_h/N)^2 / n_h} \Bigr) .
```

For 40 photographs in proportional strata and $`\alpha = 0.05`$ the margin is $`s = 19.4`$ percentage points, so the limit of 80% would require 40 confirmations. The exact test permits three photographs without confirmation. Strata are consequently not used.

**From the reference labels to the condition of the plants.** Suppose that a share $`q`$ of the photographs has a reference label that differs from the condition that the panel would state. An exchange of labels with this probability is a change of the distribution with a distance of at most $`q`$, so Proposition 13 gives $`r^* \le r + q / c`$ for the selective risk $`r^*`$ with respect to the panel. With the limits of the [external criteria](promotion.md), which are $`r = 10\%`$, $`c = 50\%`$ and $`q = 20\%`$, this bound is 50%. The review thus excludes labels that are largely wrong, and it does not transfer the limit of 10% from the reference labels to the condition of the plants. For two classifiers, only photographs matter on which their answers differ. If a share $`q_d`$ of the photographs has a wrong label and different answers of the two, the difference of their accuracies changes by at most $`2 q_d`$. The [protocol for a prospective validation](prospective.md) therefore requires that the experts classify every photograph of the test partition.

## 11. Guarantees over the life of a model

The previous statements concern single decisions. A model passes through a sequence of them: several candidates are evaluated on the same photographs, one of them is released with a threshold, and the service then monitors its images until it raises an alarm. This section combines the statements, first under an assumption on the monitor and then without it.

The registry evaluates candidates for the field only after a declaration. Declaration $`j`$ fixes the candidates, their order, the limits of all criteria, the served model with which they are compared, and the photographs. No photograph of its test partition may occur in a data set that was examined before. All candidates are numbered $`i = 1, 2, \dots`$ through all declarations, and candidate $`i`$ is tested at the level $`\alpha_i = \alpha / (i (i + 1))`$. A declaration ends with the first release. Let $`\mathcal F_j`$ describe everything that is known at the time of declaration $`j`$, together with its selection and calibration partitions, from which the thresholds follow.

**Assumption 2.** *Conditionally on $`\mathcal F_j`$, the groups of test partition $`j`$ are independent with at most $`M`$ photographs each.*

**Assumption 3.** *The bundle that is deployed is the one that was evaluated, and it gives the same answers.*

**Assumption 4.** *After a release and until the images change, the p-value $`p_t`$ of every image is valid conditionally on everything that happened before this image, so that $`\mathbb E [ f(p_t) \mid \text{past} ] \le 1`$ for the decreasing densities $`f`$ of the [monitor](../statistics.md).*

A candidate is called inadmissible if it violates at least one statistical criterion on at least one collection, with expectations conditional on $`\mathcal F_j`$. The criteria are those of the [promotion rules](promotion.md): accuracy, recall of each class and Brier score relative to the served model, and the selective risk and the coverage of the complete policy.

**Theorem 4** (derived; conditional guarantee). *Under Assumptions 2 to 4, the following statements hold.*

*(i) The probability that an inadmissible candidate is ever released is at most $`\alpha`$, for any number of declarations and candidates. With probability at least $`1 - \alpha`$, every model that is ever released satisfied all criteria of its declaration, which includes a selective risk below $`r`$ at its threshold.*

*(ii) After a release, let $`\tau`$ be the number of images until the first alarm of the monitor with the limit $`c`$ while the images have not changed. Then $`\mathbb E\, \tau \ge c`$, and $`\mathbb P(\tau \le n) \le n / c`$ for every $`n`$.*

*Proof.* (i) Consider the candidate with the number $`i`$ and let it belong to declaration $`j`$. This is determined by $`\mathcal F_j`$. Condition on $`\mathcal F_j`$. The candidate, its threshold, the served model and the limits are then fixed, and the groups of the test partition are independent. Suppose that the candidate violates a criterion on a collection. The e-value of this criterion has expectation at most one by Proposition 5, and it has to reach $`1/\alpha_i`$ for a release, which has probability at most $`\alpha_i`$. The expectation over $`\mathcal F_j`$ and the sum over $`j`$ give the same bound without the condition, because the candidate belongs to one declaration only. The sum over all numbers is at most $`\alpha \sum_i \bigl( \frac{1}{i} - \frac{1}{i+1} \bigr) = \alpha`$. The order in which the declared candidates are evaluated may depend on earlier results, since the bound concerns the union over a fixed list. (ii) The statistic of the monitor satisfies $`M_t \le R_t`$ with $`R_t = (R_{t-1} + 1) f(p_t)`$ and $`R_0 = 0`$, and $`R_t - t`$ is a supermartingale. At the time $`\tau \wedge n`$ this gives $`c\, \mathbb P(\tau \le n) \le \mathbb E\, R_{\tau \wedge n} \le \mathbb E (\tau \wedge n) \le n`$, and $`n \to \infty`$ gives $`c \le \mathbb E\, \tau`$ if $`\tau`$ is finite. $`\blacksquare`$

The declaration is the essential condition. A candidate that is developed after the results of a test partition are known depends on this partition, and no bound holds for it. An exception would be a registry that reveals nothing but the word rejected. Until the first release, the candidate in position $`i`$ would then be a fixed function of $`i - 1`$ rejections, and the union bound would extend to candidates that are developed in response to them. The registry stores the values of all criteria, so it does not rely on this argument.

### An unconditional bound

Assumption 4 is not a property of the images alone. The p-values of the service are computed from a finite number of calibration leaves, and for some samples of these leaves all p-values are too small. The construction in [statistics.md](../statistics.md) makes them valid for all later images at once with probability at least $`1 - \delta`$ over the calibration leaves, with $`\delta = 0.05`$. The following assumption refers to the images only.

**Assumption 5.** *The calibration leaves of the novelty test of a candidate are independent draws from a population $`N`$ of photographs, given the first half of its reference leaves. After the release and until a change, the images are independent draws from the same population $`N`$, and they are independent of everything that happened before the release.*

**Theorem 5** (derived; unconditional guarantee for a fixed horizon). *Let Assumptions 2, 3 and 5 hold. Fix a number $`J`$ of declarations and horizons $`n_1, \dots, n_J`$, and let the candidates of declaration $`j`$ use at most $`m_j`$ different novelty tests. The probability that an inadmissible model is ever released, or that for some $`j \le J`$ the monitor raises a false alarm within the first $`n_j`$ images after the release from declaration $`j`$, is at most*

```math
\alpha + \sum_{j=1}^{J} \Bigl( \frac{n_j}{c} + m_j\, \delta \Bigr) .
```

*For one declaration whose candidates share one novelty test, the bound is $`\alpha + n / c + \delta`$.*

*Proof.* Let $`C_j`$ be the event that the bounds of all $`m_j`$ novelty tests of declaration $`j`$ hold simultaneously for their calibration leaves. By the construction of the bounds and the union bound, $`\mathbb P(C_j^c) \le m_j \delta`$. The event depends on the calibration leaves alone, so it belongs to $`\mathcal F_j`$ and precedes the release. Let $`B_j`$ be the event of a false alarm within the first $`n_j`$ images after the release from declaration $`j`$. On $`C_j`$, the value $`\hat p`$ of the service is at least the true tail probability $`U(s)`$ of every score $`s`$. An image after the release is a draw from $`N`$ that is independent of the past, so $`U`$ of its score is a valid p-value given the past, and so is $`\hat p`$. Assumption 4 therefore holds conditionally on everything up to the release, and Theorem 4 (ii) gives $`\mathbb P(B_j \cap C_j) \le n_j / c`$. Statement (i) of Theorem 4 does not use Assumption 4. The union of the events has at most the stated probability. $`\blacksquare`$

The three terms have different origins, and none of them can be omitted. The first is the error of the statistical promotion. The second is the error of the sequential monitoring. It grows with the horizon, and for $`n \ge c`$ the bound says nothing. The third is the uncertainty of the calibration. Without the correction for the calibration sample, the service would use the marginal conformal p-values, and the bound $`n / c`$ would be wrong. In a simulation with 20 calibration leaves, a limit of $`c = 100\,000`$ and a horizon of 1,000 images, for which $`n / c`$ is 1%, a monitor with marginal p-values raises a false alarm in 6.3% of 8,000 deployments, and the corrected values lead to none. The factor $`m_j`$ is necessary because the released candidate is selected, and the selection can favour a candidate whose calibration sample is unusual. The final method and the served model of this study use the same representation and the same calibration leaves, so $`m_j = 1`$ for them. A candidate with another representation has a novelty test of its own and increases $`m_j`$ by one.

With $`\alpha = \delta = 0.05`$ and $`c = 10\,000`$, the bound is 20% for the first 1,000 images after one release. For the model that is served now, which is released for the laboratory, the first term does not apply, because its evidence originates from cross-validation. What remains is a probability of at most 15% for a false alarm within the first 1,000 unchanged images.

### Conditional, marginal and simultaneous statements

Theorem 4 is conditional. It bounds the error probability for every outcome $`\mathcal F_j`$ of the earlier events, provided that Assumption 4 holds for the calibration leaves at hand. Nobody can verify this for a given set of leaves. Theorem 5 is marginal over the calibration leaves. It makes no statement about a deployment with known calibration leaves, because $`C_j`$ either holds for them or does not. Both theorems are simultaneous over the criteria, the collections and the candidates, since they bound the probability that any of the errors occurs. Statement (i) is also simultaneous over an unlimited number of declarations. The selective risk in statement (i) is an expectation over repeated samples of groups from the strata of the test partition. It is not a statement about a single photograph or about a single class.

### Indefinite operation

Theorem 5 fixes the number of declarations and the horizons in advance. For the promotion, no restriction is necessary. For the monitor, no bound of this form can hold without a horizon.

**Proposition 17** (derived). *Let the images be unchanged, independent and identically distributed, and let the smallest possible value of $`\hat p`$ have a positive probability and a bet above one. Then the monitor raises a false alarm with probability one in an unlimited operation.*

*Proof.* The smallest value is $`b_1 = 0.023`$, and there the densities are $`0.5\, b_1^{-0.5} = 3.27`$ and $`0.8\, b_1^{-0.2} = 1.70`$. Nine consecutive images with this value raise the statistic above $`c = 10\,000`$ from every state. Divide the images into disjoint blocks of nine. Each block consists of such images with the same positive probability, independently of the others, so almost surely one of them does. $`\blacksquare`$

Three ways lead to a guarantee without a horizon, and the project uses the first. The expected number of images until a false alarm is at least $`c`$ in every state, which describes a rate and not a probability. Second, a monitor that does not restart its product has a probability of at most $`\varepsilon`$ of ever raising a false alarm at the limit $`1/\varepsilon`$, by the inequality of Ville (1939). With uniformly distributed p-values, however, the logarithm of its two products decreases on average by 0.19 and 0.02 for each unchanged image, so the delay after a change grows in proportion to the time before the change. Third, the limits can increase from release to release such that $`\sum_j (n_j / c_j + m_j \delta_j)`$ converges, which requires wider bounds for every later novelty test.

### Conditions that the theorems do not cover

Assumption 2 is conditional on the days of the test partition, so a release is supported for these days, and Proposition 11 determines how many days a wider statement requires. Groups that show the same plant violate it, which Proposition 12 quantifies. The review of the labels precedes the evaluation and reveals the answers of the panel to single photographs of the test partition. Each answer belongs to one group, so groups that are independent remain independent given these answers. The criteria compare the answers with the published reference labels. They concern the condition of the plants only as far as these labels are correct. The review of Section 10 is an additional test, and the registry numbers its samples in the same way as the candidates, so the probability that it ever accepts labels of which at most 80% can be confirmed is at most 5%. If this error is included, the bound of Theorem 5 increases by this amount.

Assumption 5 requires that the images in service come from the population of the calibration leaves. A novelty test that was calibrated on PlantVillage describes photographs of single leaves on a uniform background. For photographs from farms the assumption is violated from the first image, and the alarm that follows is correct and not false. A model that is released for the field therefore needs a novelty test whose calibration leaves were sampled in the field. Part (ii) of Theorem 4 bounds false alarms and gives no guarantee that a change is detected, because a change that leaves the p-values of the novelty test unaffected produces no evidence.

## 12. Source accuracy and target accuracy

Across many models and data sets, the target accuracy is often an increasing function of the source accuracy (Miller et al., 2021). This regularity is empirical. It does not follow from Theorem 1, and it does not hold for shifts in which the source data contain a feature that predicts the class only in the source domain. The [audit](audit.md) shows that the background of PlantVillage is such a feature. A selection of models by their PlantVillage accuracy is therefore not justified, and the study specifies all choices that affect the target evaluation in the [protocol](protocol.md).

## 13. Scope of the statements

The following table states for each guarantee which quantity is random and which population the conclusion concerns. None of the conclusions extends to other farms, seasons, devices or cultivars.

| Statement | Random quantity | Population of the conclusion | Condition that the design does not establish |
|---|---|---|---|
| Certificates of Propositions 6 to 8 | the groups of the calibration partition | photographs of the sampled days with the proportions of the partition | independent groups; no plant in several groups |
| Conformal sets, Proposition 10 | the calibration photographs and a new one | the same strata in the same proportions | the new photograph comes from one of the sampled strata |
| Release criteria, Theorem 4 (i) | the groups of the test partition | photographs of the sampled days, with their reference labels | independent groups |
| Review of the labels, Proposition 15 | the draw of the registry | the photographs of the test partition | answers that do not depend on the rest of the sample |
| False alarms, Theorem 5 | the calibration leaves and the images | images from the population of the calibration leaves | independent images of different leaves |
| Intervals and tests over days, Section 9 | the sampled days | a population of days, approximately | days that are representative and independent |

## 14. Open questions

The study does not determine whether the class-conditional distributions of the features change in a way that an affine map can represent. A positive result for one pair of domains does not imply that it holds for another region or season. It is a conjecture that representations learned without labels on large collections of natural images reduce the limit of the representation and the transfer gap at the same time. The experiments estimate both terms for three networks, which is insufficient for a general conclusion.

## References

A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan and L. Lei, Learn then test: calibrating predictive algorithms to achieve risk control, arXiv:2110.01052, 2021. J.-D. Bancal and P. Sekatski, Simple Buehler-optimal confidence intervals on the average success probability of independent Bernoulli trials, arXiv:2212.12558, 2022. R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani, Predictive inference with the jackknife+, *The Annals of Statistics* 49, 2021. R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani, Conformal prediction beyond exchangeability, *The Annals of Statistics* 51, 2023. S. Ben-David, J. Blitzer, K. Crammer and F. Pereira, Analysis of representations for domain adaptation, *Advances in Neural Information Processing Systems* 19, 2007. S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira and J. W. Vaughan, A theory of learning from different domains, *Machine Learning* 79, 2010. S. Ben-David, T. Lu, T. Luu and D. Pál, Impossibility theorems for domain adaptation, *AISTATS*, 2010. D. C. Dowson and B. V. Landau, The Fréchet distance between multivariate normal distributions, *Journal of Multivariate Analysis* 12, 1982. R. El-Yaniv and Y. Wiener, On the foundations of noise-free selective classification, *Journal of Machine Learning Research* 11, 2010. Y. Geifman, G. Uziel and R. El-Yaniv, Bias-reduced uncertainty estimation for deep neural classifiers, *ICLR*, 2019. S. Greenberg and M. Mohri, Tight lower bound on the probability of a binomial exceeding its expectation, *Statistics and Probability Letters* 86, 2014. A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf and A. Smola, A kernel two-sample test, *Journal of Machine Learning Research* 13, 2012. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, On calibration of modern neural networks, *ICML*, 2017. W. Hoeffding, On the distribution of the number of successes in independent trials, *The Annals of Mathematical Statistics* 27, 1956. W. Hoeffding, Probability inequalities for sums of bounded random variables, *Journal of the American Statistical Association* 58, 1963. O. Ledoit and M. Wolf, A well-conditioned estimator for large-dimensional covariance matrices, *Journal of Multivariate Analysis* 88, 2004. Z. C. Lipton, Y.-X. Wang and A. Smola, Detecting and correcting for label shift with black box predictors, *ICML*, 2018. J. P. Miller, R. Taori, A. Raghunathan, S. Sagawa, P. W. Koh, V. Shankar, P. Liang, Y. Carmon and L. Schmidt, Accuracy on the line: on the strong correlation between out-of-distribution and in-distribution generalization, *ICML*, 2021. I. Olkin and F. Pukelsheim, The distance between two random vectors with given dispersion matrices, *Linear Algebra and its Applications* 48, 1982. L. Rüschendorf, Random variables with maximum sums, *Advances in Applied Probability* 14, 1982. H. Shimodaira, Improving predictive inference under covariate shift by weighting the log-likelihood function, *Journal of Statistical Planning and Inference* 90, 2000. F. E. Satterthwaite, An approximate distribution of estimates of variance components, *Biometrics Bulletin* 2, 1946. B. Sun, J. Feng and K. Saenko, Return of frustratingly easy domain adaptation, *AAAI*, 2016. R. J. Tibshirani, R. F. Barber, E. J. Candès and A. Ramdas, Conformal prediction under covariate shift, *Advances in Neural Information Processing Systems* 32, 2019. V. N. Vapnik, *Statistical Learning Theory*, Wiley, 1998. J. Ville, *Étude critique de la notion de collectif*, Gauthier-Villars, 1939. V. Vovk and R. Wang, Combining p-values via averaging, *Biometrika* 107, 2020. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005. H. Zhao, R. T. des Combes, K. Zhang and G. J. Gordon, On learning invariant representations for domain adaptation, *ICML*, 2019.
