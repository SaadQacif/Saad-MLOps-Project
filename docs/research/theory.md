# Theoretical framework

This chapter defines the quantities that the study measures and states what can and cannot be concluded from them. Each statement is marked as established, with its source, or as derived for this project, with a complete proof. The derived statements are elementary consequences of known results. They are included because the experiments use them directly, and no novelty is claimed for them. Section 9 collects the open questions.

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

The proxy distance $`2(1 - 2e)`$ with $`e = (e_P + e_Q)/2`$, introduced by Ben-David and co-authors (2007), is thus twice a lower bound of the total variation distance. A domain classifier with an error close to zero proves that the two distributions have nearly disjoint supports in the feature space.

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

Both require the inverse of an estimated covariance matrix. With $`n`$ observations in dimension $`d`$ the sample covariance has rank at most $`n - 1`$, and its small eigenvalues are strongly biased towards zero when $`d/n`$ is not small. The inverse square root amplifies them. All covariance matrices are therefore replaced by $`(1 - \rho)\,\hat\Sigma + \rho\, \frac{\operatorname{tr} \hat\Sigma}{d}\, I`$ with the intensity $`\rho`$ of Ledoit and Wolf (2004), which is computed from the features alone. The condition number is then at most $`1 + d (1 - \rho)/\rho`$. The cost is $`O(n d^2)`$ for the covariances and $`O(d^3)`$ for the eigenvalue decompositions.

**Proposition 2** (derived). *Let $`\mathcal H`$ be the class of classifiers $`h(z) = \operatorname{arg\,max}_y (w_y^\top z + b_y)`$ and let $`T`$ be an invertible affine map. Then $`\{ h \circ T : h \in \mathcal H \} = \mathcal H`$. Consequently $`\inf_{h \in \mathcal H} R_Q(h)`$ is the same before and after an alignment.*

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

Alignment is therefore harmful when the domains differ only in their class proportions, and the harm grows with the separation of the classes. For $`|\rho - \pi| > 1/2`$ the boundary lies beyond the mean of one class. The proposition describes negative transfer in the simplest case. In practice class proportions and class-conditional distributions change together, and the experiments measure the balance of the two effects by varying the class proportions of the adaptation partition.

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

## 6. Selective classification

A selective classifier consists of a classifier $`h`$, a score $`s : \mathcal X \to \mathbb R`$ and a threshold $`t`$. It answers when $`s(X) \ge t`$. Its coverage and its selective risk on $`Q`$ are

```math
c(t) = Q(s(X) \ge t), \qquad r(t) = Q\bigl( h(X) \ne Y \mid s(X) \ge t \bigr)
```

(El-Yaniv and Wiener, 2010). The area under the risk-coverage curve summarizes both over all thresholds. Its minimum for a given error rate is attained when every correct answer has a higher score than every error, and the excess over this minimum measures the quality of the score separately from the accuracy of the classifier (Geifman, Uziel and El-Yaniv, 2019).

A small selective risk at a small coverage does not constitute successful adaptation. A classifier that rejects nearly all target images may have a small risk on the remainder, while it provides no information for the images that were submitted. The study therefore reports the coverage with every selective risk, and for each class.

A threshold that is selected on data requires a correction for the selection. The following procedure combines an exact binomial test with the principle of fixed-sequence testing of Angelopoulos and co-authors (2021). It accounts for the dependence between images of the same acquisition group.

Let the calibration partition consist of $`G`$ groups that are drawn independently from the population of groups that is served. One image is drawn uniformly at random from each group, independently of the scores and the labels. Let $`r(t)`$ be the selective risk of such an image, so that every group has the same weight. At the threshold $`t`$, let $`M(t)`$ be the number of drawn images that are answered and $`K(t)`$ the number of errors among them. For a risk limit $`r`$ define

```math
p(t) = \mathbb P\bigl( \mathrm{Bin}(m, r) \le k \bigr) \quad \text{at } m = M(t),\ k = K(t), \qquad p(t) = 1 \text{ if } M(t) = 0 .
```

Let $`t_1 > t_2 > \dots > t_m`$ be thresholds that are fixed in advance, and let $`H_j`$ be the hypothesis $`r(t_j) \ge r`$.

**Proposition 5** (derived). *Let $`\hat t`$ be the last threshold in the sequence before the first $`j`$ with $`p(t_j) > \alpha`$. The probability that $`\hat t`$ exists and that its selective risk is at least $`r`$ is at most $`\alpha`$.*

*Proof.* The drawn images are independent and identically distributed. Conditionally on $`M(t_j) = m`$, the number of errors $`K(t_j)`$ therefore follows the distribution $`\mathrm{Bin}(m, r(t_j))`$. Under $`H_j`$ this distribution is stochastically larger than $`\mathrm{Bin}(m, r)`$, so $`\mathbb P(p(t_j) \le \alpha \mid M(t_j) = m) \le \alpha`$ for every $`m`$, and the same bound holds without the condition. Let $`j_0`$ be the smallest index for which $`H_{j_0}`$ is true. If the selective risk at $`\hat t = t_j`$ is at least $`r`$, then $`H_j`$ is true and $`j \ge j_0`$. The procedure reaches $`t_j`$ only if $`p(t_i) \le \alpha`$ for all $`i \le j`$, in particular for $`i = j_0`$. The index $`j_0`$ is determined by the population and not by the sample, so the probability of this event is at most $`\alpha`$. $`\blacksquare`$

The test is conditional on the drawn image of each group and does not use the others. A test on the means of all images of a group is also valid, but the available tests for bounded means require considerably more groups than the exact binomial test. At a limit of $`r`$ and without a single error, at least $`\log \alpha / \log(1 - r)`$ answered groups are necessary, which is 59 for $`r = 0.05`$, 29 for $`r = 0.1`$ and 14 for $`r = 0.2`$ at $`\alpha = 0.05`$.

The guarantee holds for the domain from which the calibration groups were drawn. It does not extend to another region, camera or season. A threshold calibrated on the source gives no guarantee on the target.

## 7. Conformal prediction

Let $`S_1, \dots, S_n`$ be nonconformity scores of calibration examples and $`S_{n+1}`$ the score of a new example. If the $`n + 1`$ scores are exchangeable, the prediction set that contains every label whose score is at most the $`\lceil (1 - \alpha)(n + 1) \rceil`$-th smallest calibration score contains the true label with probability at least $`1 - \alpha`$ (Vovk, Gammerman and Shafer, 2005). This is an established result that holds for every distribution and every classifier. Its assumption is exchangeability.

**Proposition 6** (a special case of Barber et al., 2023; proof included for completeness). *If the calibration examples are independent draws from $`P`$ and the new example is an independent draw from $`Q`$, the coverage is at least $`1 - \alpha - d_{\mathrm{TV}}(P, Q)`$.*

*Proof.* Conditionally on the calibration examples, the event that the prediction set contains the true label is an event for the new example alone. Its probabilities under $`P`$ and $`Q`$ differ by at most $`d_{\mathrm{TV}}(P, Q)`$. The expectation over the calibration examples and the coverage under $`P`$ give the statement. $`\blacksquare`$

By Proposition 1, a domain classifier with small errors proves that $`d_{\mathrm{TV}}(P, Q)`$ is close to one. The guarantee is then vacuous, and calibration on PlantVillage permits no statement about the coverage in the field. Under covariate shift with a known density ratio, weighted conformal prediction restores the guarantee (Tibshirani et al., 2019). The ratio is not defined where the supports are disjoint, which excludes this method for the domains considered here. The study therefore calibrates on the target calibration partition, where the groups are exchangeable by construction, and reports the coverage obtained from source calibration only to quantify the violation.

## 8. Source accuracy and target accuracy

Across many models and data sets, the target accuracy is often an increasing function of the source accuracy (Miller et al., 2021). This regularity is empirical. It does not follow from Theorem 1, and it does not hold for shifts in which the source data contain a feature that predicts the class only in the source domain. The [audit](audit.md) shows that the background of PlantVillage is such a feature. A selection of models by their PlantVillage accuracy is therefore not justified, and the study specifies all choices that affect the target evaluation in the [protocol](protocol.md).

## 9. Open questions

The study does not determine whether the class-conditional distributions of the features change in a way that an affine map can represent. A positive result for one pair of domains does not imply that it holds for another region or season. It is a conjecture that representations learned without labels on large collections of natural images reduce the limit of the representation and the transfer gap at the same time. The experiments estimate both terms for three networks, which is insufficient for a general conclusion.

## References

A. N. Angelopoulos, S. Bates, E. J. Candès, M. I. Jordan and L. Lei, Learn then test: calibrating predictive algorithms to achieve risk control, arXiv:2110.01052, 2021. R. F. Barber, E. J. Candès, A. Ramdas and R. J. Tibshirani, Conformal prediction beyond exchangeability, *The Annals of Statistics* 51, 2023. S. Ben-David, J. Blitzer, K. Crammer and F. Pereira, Analysis of representations for domain adaptation, *Advances in Neural Information Processing Systems* 19, 2007. S. Ben-David, J. Blitzer, K. Crammer, A. Kulesza, F. Pereira and J. W. Vaughan, A theory of learning from different domains, *Machine Learning* 79, 2010. S. Ben-David, T. Lu, T. Luu and D. Pál, Impossibility theorems for domain adaptation, *AISTATS*, 2010. D. C. Dowson and B. V. Landau, The Fréchet distance between multivariate normal distributions, *Journal of Multivariate Analysis* 12, 1982. R. El-Yaniv and Y. Wiener, On the foundations of noise-free selective classification, *Journal of Machine Learning Research* 11, 2010. Y. Geifman, G. Uziel and R. El-Yaniv, Bias-reduced uncertainty estimation for deep neural classifiers, *ICLR*, 2019. A. Gretton, K. M. Borgwardt, M. J. Rasch, B. Schölkopf and A. Smola, A kernel two-sample test, *Journal of Machine Learning Research* 13, 2012. C. Guo, G. Pleiss, Y. Sun and K. Q. Weinberger, On calibration of modern neural networks, *ICML*, 2017. O. Ledoit and M. Wolf, A well-conditioned estimator for large-dimensional covariance matrices, *Journal of Multivariate Analysis* 88, 2004. Z. C. Lipton, Y.-X. Wang and A. Smola, Detecting and correcting for label shift with black box predictors, *ICML*, 2018. J. P. Miller, R. Taori, A. Raghunathan, S. Sagawa, P. W. Koh, V. Shankar, P. Liang, Y. Carmon and L. Schmidt, Accuracy on the line: on the strong correlation between out-of-distribution and in-distribution generalization, *ICML*, 2021. I. Olkin and F. Pukelsheim, The distance between two random vectors with given dispersion matrices, *Linear Algebra and its Applications* 48, 1982. H. Shimodaira, Improving predictive inference under covariate shift by weighting the log-likelihood function, *Journal of Statistical Planning and Inference* 90, 2000. B. Sun, J. Feng and K. Saenko, Return of frustratingly easy domain adaptation, *AAAI*, 2016. R. J. Tibshirani, R. F. Barber, E. J. Candès and A. Ramdas, Conformal prediction under covariate shift, *Advances in Neural Information Processing Systems* 32, 2019. V. N. Vapnik, *Statistical Learning Theory*, Wiley, 1998. V. Vovk, A. Gammerman and G. Shafer, *Algorithmic Learning in a Random World*, Springer, 2005. H. Zhao, R. T. des Combes, K. Zhang and G. J. Gordon, On learning invariant representations for domain adaptation, *ICML*, 2019.
