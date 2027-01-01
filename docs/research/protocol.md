# Research protocol

Version 1.4, 1 January 2027. Version 1.0 of this protocol was committed before any classifier was applied to the Tanzanian collections. The history of this file records every later change, and Section 13 lists deviations. The terms are defined in the [theoretical framework](theory.md), and the data are described in the [audit](audit.md).

## 1. Question

Under what conditions can a visual classifier trained on controlled laboratory imagery generalize to natural imaging environments, and how can its predictive reliability be maintained under distribution shift? The study investigates this question for the classification of potato leaves as early blight, late blight and healthy. The source domain is PlantVillage. The target domains are photographs acquired with mobile phones on farms.

The study addresses three parts of the question separately. It estimates how much of the loss in accuracy is attributable to the representation, to the dependence on the background of the source images, and to a difference in the distribution of the features that can be corrected without labels. It determines at which coverage a classifier can attain a given risk on the target. It identifies which properties of the images cause the errors.

## 2. Domains and partitions

The source is the potato subset of PlantVillage, with 2,152 photographs of 538 leaves. For the source validation, the leaves are divided into five folds, and every photograph is classified by a model that was trained without its leaf. For the evaluation on the target, a classifier is trained on all photographs.

The first target collection was published by Laizer et al. (2023) and contains photographs from farms in Tanzania, taken in January and February 2023. The second was published by Mduma and Mtali (2025) and contains photographs from December 2024. The construction of the partitions follows from three properties of these collections, which the audit describes. Many files are copies, consecutive photographs show the same leaf, and the classes were photographed on different days.

Of all files with identical content and of all near-duplicates, as defined in the audit, one photograph is retained. Contents and sets of near-duplicates that occur in several classes are excluded. Photographs of one class whose capture times follow each other within 10 seconds form a group. All partitions are assigned by group. A partition contains at most five photographs of a group, and the evaluation partitions contain equal numbers of photographs of every class.

The adaptation partition originates from days that are not used for evaluation. The two blights are evaluated on the same three days, with the same number of groups on each day, so the date and the conditions of a day do not separate them. Healthy leaves were not photographed on these days in sufficient number, and they are sampled from the second half of January. The first collection is therefore controlled for the date with respect to the two blights and not with respect to the healthy class.

| Partition | Origin | Photographs per class | Groups per class (early / late / healthy) | Use |
|---|---|---|---|---|
| Adaptation | first collection, other days | 300 | 283 / 300 / 300 | estimation of the alignment, without labels |
| Selection | first collection, evaluation days | 73 | 20 / 20 / 19 | choice of the final method |
| Calibration | first collection, evaluation days | 130 | 38 / 38 / 39 | thresholds, temperature, conformal sets |
| Test | first collection, evaluation days | 214 | 70 / 70 / 70 | confirmatory comparisons, used once |
| Replication | second collection | 546 | 130 / 201 / 125 | confirmatory comparisons, used once |

The second collection is sampled by taking every fifth photograph of each class in the order of the file numbers. Since four of five photographs are omitted, the limit between groups is 20 seconds. The healthy photographs contain no capture time, and blocks of six neighbouring photographs of the sample form a group, which corresponds to the mean size of the other groups. The manifest `research/data/targets.csv` lists every photograph with its archive, class, group, partition and SHA-256 checksum. The command `python -m potato_leaf.shift.manifest --verify` rebuilds it from the published archives.

The labels of the adaptation partition are not available to any method that is described as unsupervised. The implementation passes only the features of this partition to the alignment, and a test verifies that the predictions do not depend on any other target data. The composition of the partition nevertheless uses the labels, because it contains equal numbers of photographs of the three classes. An application without labels would receive a sample with unknown proportions. The alignments are therefore unsupervised given a sample with equal proportions, and Section 7 measures their dependence on this condition.

PlantDoc is evaluated as an exploratory set, because its results for the baseline were known before this protocol was written. No conclusion of the study is based on it.

## 3. Methods

All classifiers operate on the output of a frozen network for the central square of the image at 224 by 224 pixels. Three networks are compared. MobileNetV3-Large with 1,280 outputs is the served network and was trained with labels on ImageNet. ResNet-50 with 2,048 outputs was also trained with labels on ImageNet and serves as a second supervised representation of larger capacity. DINOv2 ViT-S/14 with 384 outputs was trained without labels on 142 million images (Oquab et al., 2023). The weights are identified by checksums in `research/params.yaml`.

The classifier is a multinomial logistic regression with standardized features, balanced class weights and the L2 penalty of the baseline, $`\alpha = 100`$, for all networks. The penalty is not tuned. The objective is minimized by Newton steps until its gradient vanishes up to rounding. A support vector machine with a Gaussian kernel is evaluated for two alignments, to determine whether the conclusions depend on the linear classifier.

Four sets of training images are compared, each derived from the same PlantVillage photographs. The first contains the original photographs. The second adds photometric and geometric variations. The third adds the segmented leaf and the leaf on a random background to the originals. The fourth is the set of the served recipe, which combines all variations.

Four alignments are compared with the absence of an alignment. They match the mean, the mean and the variance of each feature, the mean and the covariance by CORAL, and the mean and the covariance by the optimal transport map. The covariance matrices are regularized with the shrinkage intensity of Ledoit and Wolf. The alignments are fitted on the adaptation partition without labels, and the classifier is trained on the transformed source features.

The complete matrix contains 30 cells: each network with each set of training images, each network with each alignment on the set of the served recipe, and the support vector machine without alignment and with CORAL. All cells are evaluated on identical images. A cell is not added after the evaluation unless it is reported as exploratory.

## 4. Hypotheses

Three hypotheses are tested on the test partition of the first target collection. The first is that the DINOv2 representation has a higher balanced accuracy than the MobileNetV3 representation, with the training images of the served recipe and without alignment. The second is that background randomization increases the balanced accuracy, compared with original photographs and averaged over the three networks. The third is that CORAL increases the balanced accuracy, compared with no alignment and averaged over the three networks.

Each hypothesis is tested with a two-sided test at the level of 5% after adjustment by the method of Holm (1979) for the three hypotheses. A difference below 5 percentage points is considered of no practical relevance, regardless of its significance. The direction of a significant effect is reported also if it contradicts the hypothesis.

The same three comparisons are computed on the second target collection, which is not used for adaptation, selection or calibration. A result is described as replicated if the difference has the same sign and its adjusted p-value is below 5% there.

## 5. Metrics

The primary metric is the balanced accuracy, the mean recall of the three classes. It does not depend on the class proportions, which are determined by the sampling in all collections. The secondary metrics are the macro-averaged F1 score, precision and recall of each class, the confusion matrix, the negative log-likelihood, the Brier score, the expected calibration error with 15 bins of equal size, the area under the risk-coverage curve with its excess over the optimum, the coverage at observed risks of 5%, 10% and 20%, the rate of rejection by the novelty test, the latency and the memory.

## 6. Statistical analysis

The group is the unit of the statistical analysis. The number of groups determines the precision, and it is limited by the early blight photographs in the first collection. If two methods disagree in correctness on 20% of the photographs and the correlation within a group is 0.5, the standard error of a difference in balanced accuracy is 2.6 percentage points on the test partition and 1.7 on the replication partition. Differences of 9 and 6 percentage points, respectively, are then detected with a probability of 80% at the most stringent level of the procedure. A non-significant result on the test partition consequently does not establish the absence of an effect of practical relevance, and the report states the interval in every case.

Confidence intervals are obtained by resampling groups with replacement within the classes, with 2,000 repetitions. The p-value of a paired comparison is obtained by exchanging the predictions of the two methods within randomly chosen groups, with 10,000 repetitions. This test is exact under the hypothesis that the two methods are exchangeable within every group. It does not require a normal approximation.

The hypotheses of Section 4 are confirmatory. All other comparisons are descriptive. They are reported with intervals and without a claim of significance.

## 7. Sensitivity analyses

The following analyses change one choice at a time and are evaluated on the test partition. They are descriptive and have no influence on the selection of a method. The penalty takes the values 10, 30, 100, 300 and 1,000, without alignment and with CORAL. The shrinkage intensity takes the values 0, 0.01, 0.1, 0.5 and 1. The size of the adaptation set is reduced to 30, 90 and 300 photographs. The class proportions of an adaptation set of 100 photographs are changed to 80%, 10% and 10%, with each class in turn as the majority. The last analysis measures the negative transfer that the theoretical framework predicts if the class proportions of the two domains differ. The source moments are estimated from equal numbers of photographs per class instead of the PlantVillage proportions. All analyses that involve a random subset are repeated with five subsets.

The value of labels is measured by training on 30, 90, 300 and 900 labelled photographs of the adaptation partition, alone and together with the source. The result serves as an empirical supervised reference. It is not an upper bound, because class and acquisition are confounded in this partition, and because another classifier or a larger sample could attain a higher accuracy.

The distance between the domains is estimated before and after each alignment by the maximum mean discrepancy with a permutation test and by the proxy A-distance. Both compare one photograph of each PlantVillage leaf with one photograph of each group of the selection partition, which was not used to fit the alignment.

## 8. Selection of the final method

The cell with the highest balanced accuracy on the selection partition is designated as the final method. The labels of the selection partition are not used for any other purpose. Its images also serve, without labels, to define the grid of thresholds and to estimate the distance between the domains. The result of the final method on the test partitions is reported next to the result of a selection by the PlantVillage accuracy, in order to quantify the value of a small labelled sample from the target.

## 9. Selective classification and calibration

Three scores derived from the probabilities are compared: the maximum, the margin between the two largest values, and the negative entropy. Two scores are derived from the features: the mean cosine similarity to the five nearest training images and the Mahalanobis distance to the nearest class mean. For each score the study reports the risk-coverage curve on the test partitions and the rejection rate of each class.

For the baseline, for the final method and for the method selected by the PlantVillage accuracy, a threshold on the maximum probability is determined on the calibration partition by the procedure of the theoretical framework, for risk limits of 5%, 10% and 20% at the confidence level of 95%. The grid contains ten percentiles of the scores on the selection partition, from the 50th to the 5th, so it is fixed before the calibration labels are used. The test begins with the 50th percentile, at which about half of the photographs are answered, because a stricter threshold would leave too few groups for a test. The certification for a risk of 5% requires at least 59 answered groups without an error, so it can fail for a lack of data, and this case is distinguished from an excessive risk. The risk and the coverage of the threshold are then evaluated on the test partitions. If no threshold satisfies a limit, this is reported as the result. The guarantee applies to the population from which the groups of the first collection were drawn, under the assumption that Section 6 of the theoretical framework states. It does not apply to the second collection, on which the same threshold is evaluated to measure the violation.

Temperature scaling is fitted on held-out source leaves and, separately, on the calibration partition. Conformal prediction sets with a nominal coverage of 90% are calibrated in the same two ways. The comparison quantifies the error of a calibration that is performed on the wrong domain.

A classifier that rejects nearly all images of the target is not considered reliable. Every selective risk is reported with its coverage, and a method with a coverage below 20% is described as not applicable to the target.

## 10. Analysis of failures

The dependence on single properties of the image is measured by controlled changes of PlantVillage photographs, whose disease is known and does not change. Twenty changes are applied to one photograph of each leaf: two backgrounds, three framings, two scales, two levels of brightness, two of the white balance, one of the saturation, two of blur, one of resolution, one of compression, two orientations and two levels of occlusion. The classifiers are evaluated on held-out leaves by cross-validation. The changes are defined in `src/potato_leaf/shift/perturb.py` and were fixed before any classifier was applied to them. A change shows a causal effect of the manipulated property on the prediction. It does not establish that the same property causes the errors on field photographs, which is assessed by comparing the errors on both.

The severity of the disease is approximated by the proportion of the segmented leaf that is not green, and the recall is reported by quarter of this proportion. On the target, the errors are related to properties that can be computed from the image: brightness, contrast, sharpness and the share of green pixels. The images with the most confident errors are inspected and assigned to categories. This inspection is qualitative and was not performed by a plant pathologist.

## 11. Criteria for promotion

The [external criteria](promotion.md) are applied once, to the final method as the candidate and the baseline as the served model, on the test partition. Their limits are a loss of 5 percentage points in the recall of a class, an increase of 0.02 in the scaled Brier score, a selective risk of 10%, a coverage of 50%, a latency of 200 ms per image on one processor thread and a memory of 1,000 MB, at an error probability of 5%. The threshold of each model is the one determined on the calibration partition for a risk of 10%. A model without such a threshold does not satisfy the criterion for coverage.

## 12. Computation

The features are computed once per network and image. They are stored under an identifier that depends on the weights, the code that prepares the images and the manifests. For each network, the study requires approximately 34,000 evaluations and 170 fits of a classifier, which corresponds to at most two hours on a machine with four processor cores. All experiments run on processors without a graphics card. Seeds, package versions, processor type, durations and memory are recorded in the results.

## 13. Deviations

Version 1.1 adds one analysis. It was added before any classifier was applied to a photograph of the target, and it does not involve such photographs. Its result for MobileNetV3 was known when this version was committed, and its results for the other two networks were not. In one photograph of each PlantVillage leaf, every square of a grid of seven by seven squares is replaced by the mean colour of ImageNet, one at a time (Zeiler and Fergus, 2014). The influence of a square is the absolute change of the log-odds of the true class, for a classifier that was trained without the leaf. The analysis reports the proportion of the total influence that falls on the background, in relation to the proportion of its area. It compares the classifiers that were trained on original photographs, with random backgrounds and with the served recipe, for each network. The analysis is descriptive. The influence of a square depends on the colour that replaces it, so it characterizes the classifier under this intervention and does not identify a causal mechanism.

Version 1.2 was written after the first complete run of the study, whose results were known. It contains one correction, three additions and one clarification.

The correction concerns the novelty test. The deployed service fits this test on the original PlantVillage photographs. The first run fitted it on the four versions of the served recipe, which describes a different and more tolerant test. In the first run, the test on the MobileNetV3 representation rejected 42.8% of the PlantDoc images, 17.4% of the test partition and 16.7% of the replication partition. These values are superseded, and the report contains the values of the test as it is deployed. No other result depends on the test.

The additions are exploratory. They were motivated by the observation that the recall of early blight on the second collection was below 20% for all 30 cells. First, the task is divided into the detection of a disease and the identification of the blight, and the balanced accuracy of each part is reported. Second, two references with target labels are evaluated on the second collection. One is trained on the adaptation partition of the first collection, and the other on the remaining groups of the second collection in a cross-validation with five folds. Third, the alignments with source moments from equal numbers of photographs per class, which Section 7 defines as a sensitivity analysis on the test partition, are also evaluated on the second collection. No confirmatory statement is based on these analyses.

The clarification concerns the selection of the final method. Two cells attained the highest balanced accuracy on the selection partition, with 171 of 219 photographs classified correctly. The implementation of version 1.0 selects the first in the order of the matrix in this case, which is MobileNetV3 with photometric variations. The report also states the result of the other cell, DINOv2 with mean alignment.

Version 1.3 was written after all results of version 1.2 were known. It changes no partition, no method, no prediction and no confirmatory comparison. It corrects the statistical treatment of the external criteria and adds analyses that are descriptive.

The correction concerns the unit of the external criteria. Section 11 and the [promotion document](promotion.md) state limits for photographs, whereas the implementation of version 1.0 tested the means of groups, in which a group has the same weight whatever its size. The two can differ considerably, as Section 6 of the theoretical framework shows. The criteria are now tested on the sums over the photographs of each group. The abstention of the evaluated policy includes the novelty test, as in the deployed service. The threshold for the criteria is certified for photographs and does not depend on a single random draw of the calibration photographs. The latency and the memory are measured for the complete service on original photographs instead of the network alone. The evaluated model is the bundle that would be deployed, and the evidence identifies all inputs of the decision.

The theoretical framework was corrected in two statements. The harm of an alignment under label shift increases with the difference of the class proportions and is not monotone in the separation of the classes. A domain classifier with a small error shows a large total variation distance and not disjoint supports, so weighted conformal prediction is excluded for an insufficient effective overlap, an unreliable density ratio and an unverified covariate shift. The sampling model is now stated explicitly, with guarantees for independent groups that are not identically distributed.

Seven descriptive analyses were added. The certificates of Section 9 are also computed for the risk of photographs, for all nine claims together, and over 1,000 random draws. The accuracy, the calibration, the coverage and the risk of the three methods in focus are reported with equal weights for photographs and with equal weights for groups. The novelty test and the threshold are evaluated as one policy, with the deployed reference and with a reference that consists of the unlabelled adaptation partition. The overlap of the domains is described by the effective number of source photographs under an estimated density ratio, for five penalties of the domain classifier. The proportion of exchanged labels that would reconcile the results for the two blights on both collections is computed. A classifier that receives only the brightness, the contrast, the sharpness and the share of green pixels measures how far the acquisition separates the classes. The complete service is timed on original photographs. The [adjudication procedure](labels.md) defines how independent experts can verify the published labels, which has not been done.

Version 1.4 was written after all results of version 1.3 were known. It contains two numerical corrections and changes no partition, no method and no criterion. An execution of the study on another type of processor reproduced every conclusion, and it assigned 1.8% of the photographs to another class in one exploratory analysis with ResNet-50, which exceeds the limit of 1% that was set for this comparison. The limit was not changed, and the causes were corrected.

The first correction concerns the classifiers. They were fitted with the default stopping rule of scikit-learn, which ends the optimization before the minimum of the objective is reached. The predictions for photographs that are far from the training data then depend on the path of the optimization, and the path depends on the rounding of the processor. The linear classifiers are now fitted by Newton steps until the gradient vanishes up to rounding, and a test verifies the gradient. The classifiers that distinguish two domains or two groups of photographs keep the previous algorithm with a tolerance that is smaller by four orders of magnitude.

The second correction concerns the alignments with a full matrix, which are CORAL and the transport map. Six of the 2,048 features of ResNet-50 are zero in all training photographs and in the adaptation partition. The matrix product replaced them by rounding errors, and the standardization of the classifier enlarged these errors to unit variance, which affects the photographs in which such a feature is not zero. These features are now shifted and not transformed. The other two networks have no such features, and their results do not depend on this correction.

All results were computed again. The result of every hypothesis test, the selected methods, the certificates that exist and the decisions of the external criteria are unchanged. The balanced accuracy of the 30 methods changed by at most 0.92 percentage points on the selection partition, 0.78 points on the test partition and 0.55 points on the replication partition. The final method classifies 171 of the 219 photographs of the selection partition correctly and DINOv2 with mean alignment 170, so the two cells of the clarification in version 1.2 are no longer equal. Among the descriptive comparisons of the report, one interval changed its position relative to zero. The difference between the final method and the baseline on the test partition was +3.0 (-0.3 to +6.2) points and is now +3.6 (+0.3 to +6.9) points.

## References

S. Holm, A simple sequentially rejective multiple test procedure, *Scandinavian Journal of Statistics* 6, 1979. H. Laizer, N. Mduma, D. Machuve, T. Lyimo, C. Babirye, J. Swai and A. Siwingwa, Irish potato imagery dataset for early detection of crop diseases, Zenodo, doi:10.5281/zenodo.8286529, 2023. N. Mduma and R. Mtali, Irish potato leaf image dataset (healthy, early blight, late blight), Zenodo, doi:10.5281/zenodo.17553016, 2025. M. Oquab, T. Darcet, T. Moutakanni, H. Vo, M. Szafraniec, V. Khalidov et al., DINOv2: learning robust visual features without supervision, arXiv:2304.07193, 2023. M. D. Zeiler and R. Fergus, Visualizing and understanding convolutional networks, *ECCV*, 2014.
